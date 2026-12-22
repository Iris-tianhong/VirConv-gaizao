"""Small, serializable distance calibration models. No detector dependencies."""

import math
import numpy as np

EDGES = np.array([0., 10., 20., 30., 40., 50., 60., 70., np.inf])
CENTERS = np.arange(5., 80., 10.)
MULTIPLIERS = np.array([.5, 1., 1.5, 1.96, 2.5])
NOMINAL = np.array([math.erf(x / math.sqrt(2.)) for x in MULTIPLIERS])
RANGE_EDGES = np.array([0., 20., 40., 60., np.inf])
RANGE_NAMES = ('0_20', '20_40', '40_60', '60_plus')


def bin_ids(distance, edges=EDGES):
    return np.searchsorted(edges[1:-1], distance, side='right')


def pava(values, weights):
    """Weighted isotonic regression, in ascending distance order."""
    blocks = []
    for i, (value, weight) in enumerate(zip(values, weights)):
        blocks.append([i, i + 1, float(weight), float(value) * weight])
        while len(blocks) > 1 and blocks[-2][3] / blocks[-2][2] > blocks[-1][3] / blocks[-1][2]:
            right = blocks.pop()
            left = blocks.pop()
            blocks.append([left[0], right[1], left[2] + right[2], left[3] + right[3]])
    result = np.empty(len(values), dtype=np.float64)
    for lo, hi, weight, total in blocks:
        result[lo:hi] = total / weight
    return result


def curve(distance, residual, statistic, min_points, floor, monotonic):
    ids = bin_ids(distance)
    counts = np.bincount(ids, minlength=8)
    valid = counts >= min_points
    if not valid.any():
        raise ValueError('no fit distance bin has --min-bin-points observations')
    values = []
    for index in np.flatnonzero(valid):
        e = residual[ids == index].astype(np.float64)
        if statistic == 'bias':
            value = np.mean(e)
        elif statistic == 'rmse':
            value = np.mean(e * e)  # PAVA on variance, sqrt afterwards.
        elif statistic == 'p68':
            value = np.percentile(np.abs(e), 68.)
        elif statistic == 'mad':
            value = 1.4826 * np.median(np.abs(e - np.median(e)))
        else:
            raise ValueError(statistic)
        values.append(float(value))
    values = np.asarray(values)
    if monotonic:
        values = pava(values, counts[valid])
    if statistic == 'rmse':
        values = np.sqrt(values)
    if statistic != 'bias':
        values = np.maximum(values, floor)
    # Missing/sparse bins interpolate from eligible fit bins; endpoints clamp.
    filled = np.interp(CENTERS, CENTERS[valid], values)
    return {'knots_m': CENTERS.tolist(), 'values_m': filled.tolist(),
            'fit_bin_counts': counts.tolist(), 'eligible_bins': valid.tolist()}


def predict(model, distance, lidar=None):
    distance = np.asarray(distance)
    if model['kind'] == 'constant':
        scale = np.full(distance.shape, model['constant_m'], dtype=np.float64)
    elif model['kind'] == 'binned':
        scale = np.asarray(model['values_m'])[bin_ids(distance)]
    else:
        scale = np.interp(distance, model['knots_m'], model['values_m'])
    if 'lidar_edges_px' in model:
        if lidar is None:
            raise ValueError('LiDAR pixel distance required by exploratory model')
        ids = np.searchsorted(model['lidar_edges_px'], lidar, side='right')
        factors = np.asarray(model['lidar_factors'])[ids]
        scale *= np.where(distance > 60., factors, 1.)
    return np.maximum(scale, model['floor_m']) * model.get('tau', 1.)


def bias_predict(model, distance):
    if not model.get('bias_curve'):
        return np.zeros(np.asarray(distance).shape, dtype=np.float64)
    bias = model['bias_curve']
    return np.interp(distance, bias['knots_m'], bias['values_m'])


def calibrate(model, distance, residual, lidar):
    """Only the calibration partition enters this function."""
    e = residual.astype(np.float64) - bias_predict(model, distance)
    raw = predict(model, distance, lidar)
    ratio = np.abs(e) / raw
    if model['interpretation'] == 'empirical_r68':
        tau = np.percentile(ratio, 68.)
    else:
        tau = np.sqrt(np.mean(ratio * ratio))
    # Floor is applied to raw fitted scales. Do not apply a second clipping after
    # tau: that would invalidate the analytic NLL optimum / quantile calibration.
    model['tau'] = float(max(tau, 1e-12))
    return model


def fit_models(fd, fe, fl, cd, ce, cl, min_points=100, floor=.01):
    if not len(fe) or not len(ce):
        raise ValueError('fit and calibration must both contain labelled Detector VP')
    bias = curve(fd, fe, 'bias', min_points, floor, False)
    centered = fe.astype(np.float64) - np.interp(fd, bias['knots_m'], bias['values_m'])
    def base(name, kind, interpretation='gaussian_surrogate', bias_curve=None):
        return {'id': name, 'kind': kind, 'interpretation': interpretation,
                'floor_m': floor, 'bias_curve': bias_curve, 'tau': 1.,
                'center': 'bias_corrected_diagnostic' if bias_curve else 'original_prediction'}
    models = {}
    constant = base('B0_constant', 'constant')
    constant['constant_m'] = max(float(np.sqrt(np.mean(fe.astype(np.float64)**2))), floor)
    models[constant['id']] = constant
    for name, kind, stat, center in (
            ('B1_binned', 'binned', 'rmse', False),
            ('B2_distance', 'linear', 'rmse', False),
            ('R68_distance', 'linear', 'p68', False),
            ('D_std_bias', 'linear', 'rmse', True),
            ('D_mad_bias', 'linear', 'mad', True)):
        model = base(name, kind, 'empirical_r68' if stat == 'p68' else 'gaussian_surrogate', bias if center else None)
        model.update(curve(fd, centered if center else fe, stat, min_points, floor, kind == 'linear'))
        models[name] = model
    # Fixed three far LiDAR proximity strata, chosen from FIT covariates only.
    # Shrink ratio second moments toward one with min_points pseudo-observations.
    extension = dict(models['B2_distance'])
    extension['id'] = 'B3_distance_lidar'
    far = fd > 60.
    if np.count_nonzero(far) >= 3 * min_points:
        edges = np.unique(np.percentile(fl[far], [100./3, 200./3]))
        ids = np.searchsorted(edges, fl[far], side='right')
        ratio2 = (fe[far].astype(np.float64) / predict(extension, fd[far]))**2
        factors, counts = [], []
        for i in range(len(edges) + 1):
            values = ratio2[ids == i]
            n = len(values)
            counts.append(n)
            factor = math.sqrt((float(values.sum()) + min_points) / (n + min_points)) if n >= min_points else 1.
            factors.append(float(np.clip(factor, .5, 2.)))
        extension.update(lidar_edges_px=edges.tolist(), lidar_factors=factors,
                         far_fit_counts=counts, far_active_above_m=60.,
                         shrinkage_points=min_points, factor_clip=[.5, 2.])
    else:
        extension['extension_status'] = 'INSUFFICIENT_FAR_FIT_POINTS_EQUALS_DISTANCE'
    models[extension['id']] = extension
    for model in models.values():
        calibrate(model, cd, ce, cl)
    return models, bias


def metrics_from_totals(totals):
    n = totals[0]
    if n <= 0:
        return {'n': 0}
    coverage = totals[2:7] / n
    mean = totals[7] / n
    var = max(totals[8] / n - mean**2, 0.)
    third = totals[9] / n - 3 * mean * totals[8] / n + 2 * mean**3
    return {'n': int(n), 'nll': float(totals[1] / n),
            'coverage': coverage.tolist(), 'coverage_68': float(coverage[1]),
            'coverage_95': float(coverage[3]),
            'gaussian_calibration_error': float(np.mean(np.abs(coverage - NOMINAL))),
            'z_mean': float(mean), 'z_std': float(np.sqrt(var)),
            'z_skewness': float(third / var**1.5) if var > 0 else None,
            'z_abs_gt_3': float(totals[10] / n)}


def totals_for(residual, sigma, cluster, num_clusters):
    """Sufficient statistics preserve point pooling in sequence resampling."""
    z = residual.astype(np.float64) / sigma
    nll = .5 * z**2 + np.log(sigma) + .5 * math.log(2 * math.pi)
    result = np.zeros((num_clusters, 11), dtype=np.float64)
    result[:, 0] = np.bincount(cluster, minlength=num_clusters)
    result[:, 1] = np.bincount(cluster, weights=nll, minlength=num_clusters)
    for i, k in enumerate(MULTIPLIERS):
        result[:, i + 2] = np.bincount(cluster, weights=(np.abs(z) <= k).astype(float), minlength=num_clusters)
    for i, power in enumerate((1, 2, 3)):
        result[:, i + 7] = np.bincount(cluster, weights=z**power, minlength=num_clusters)
    result[:, 10] = np.bincount(cluster, weights=(np.abs(z) > 3).astype(float), minlength=num_clusters)
    return result


def paired_bootstrap(candidate, baseline, repeats, seed):
    contributing = (candidate[:, 0] > 0) & (baseline[:, 0] > 0)
    if np.count_nonzero(contributing) < 2 or repeats <= 0:
        return {'status': 'INSUFFICIENT', 'num_sequences_with_gt': int(contributing.sum())}
    rng = np.random.RandomState(seed)
    keys = ('nll', 'coverage_68', 'coverage_95', 'gaussian_calibration_error')
    values = {key: [] for key in keys}
    n = len(candidate)  # Includes sequences without points in the selected range.
    for _ in range(repeats):
        counts = np.bincount(rng.randint(n, size=n), minlength=n)
        a = metrics_from_totals(np.dot(counts, candidate))
        b = metrics_from_totals(np.dot(counts, baseline))
        if not a['n'] or not b['n']:
            continue
        for key in keys:
            values[key].append(a[key] - b[key])
    result = {'status': 'OK', 'repeats': repeats, 'num_sequences': n,
              'num_sequences_with_gt': int(contributing.sum()), 'delta': 'candidate - baseline'}
    for key in keys:
        draws = values[key]
        result[key] = {'valid_repeats': len(draws), 'median_delta': float(np.median(draws)),
                       'ci95': np.percentile(draws, [2.5, 97.5]).tolist()}
    return result


def validate_split(split, sequences):
    groups = [set(split[key]) for key in ('fit', 'calibration', 'test')]
    if any(len(group) != len(split[key]) for group, key in zip(groups, ('fit', 'calibration', 'test'))):
        raise ValueError('duplicate sequence in split')
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError('split sequences must be pairwise disjoint')
    if set.union(*groups) != set(sequences) or any(len(group) < 2 for group in groups):
        raise ValueError('split must cover every sequence, with at least two per partition')


def make_split(sequences, covariates, seed, trials=1000):
    """Balance fixed count covariates only, never residuals or model metrics."""
    n = len(sequences)
    if n < 10:
        raise ValueError('need >=10 sequences for 60/20/20 split; smoke export cannot validate G1B')
    ncal = int(round(.2 * n))
    sizes = (n - 2 * ncal, ncal, ncal)
    features = np.asarray(covariates, dtype=float)
    total = features.sum(axis=0)
    active = total > 0
    rng = np.random.RandomState(seed)
    best, best_score = None, np.inf
    for _ in range(trials):
        order = rng.permutation(n)
        parts = np.split(order, np.cumsum(sizes)[:-1])
        score = sum(np.mean((features[part].sum(axis=0)[active] / total[active] - len(part) / float(n))**2)
                    for part in parts)
        if score < best_score:
            best, best_score = parts, score
    split = {key: sorted(sequences[i] for i in part)
             for key, part in zip(('fit', 'calibration', 'test'), best)}
    split.update(seed=seed, balance_trials=trials, balance_score=float(best_score),
                 balance_features=['GT_count_0_20', 'GT_count_20_40', 'GT_count_40_60',
                                   'GT_count_60_plus', 'Car_GT_count', 'Detector_VP_count'])
    validate_split(split, sequences)
    return split
