"""G1B-D: offline sequence-disjoint metric calibration of exported Detector VP."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .export_g1a import digest, write_json
from .metrics import bootstrap as ranking_bootstrap
from .calibration_g1b import (EDGES, CENTERS, RANGE_EDGES, RANGE_NAMES, MULTIPLIERS,
                              NOMINAL, bin_ids, curve, fit_models, predict,
                              bias_predict, totals_for, metrics_from_totals,
                              paired_bootstrap, make_split, validate_split)


def csv_write(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def residual_stats(e):
    e = e.astype(np.float64)
    if not len(e):
        return {'n': 0}
    mean, std = np.mean(e), np.std(e)
    absolute = np.abs(e)
    return {'n': len(e), 'bias': float(mean), 'median': float(np.median(e)),
            'mae': float(np.mean(absolute)), 'rmse': float(np.sqrt(np.mean(e**2))),
            'std': float(std), 'mad': float(1.4826 * np.median(np.abs(e - np.median(e)))),
            'p68_abs': float(np.percentile(absolute, 68)),
            'p90_abs': float(np.percentile(absolute, 90)),
            'p95_abs': float(np.percentile(absolute, 95)),
            'skewness': float(np.mean(((e - mean) / std)**3)) if std > 0 else None,
            'p_positive': float(np.mean(e > 0)), 'p_negative': float(np.mean(e < 0))}


def load_data(root):
    config_path = root / 'export_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    complete = json.loads((root / 'export_summary.json').read_text(encoding='utf-8'))
    frames = config['frame_ids']
    if (config['mode'] != 'independent' or config['smoke_only'] or
            complete['status'] != 'COMPLETE' or complete['num_frames'] != len(frames)):
        raise ValueError('G1B requires a complete non-smoke independent-GT export')
    mapping = config['gt_manifest']
    names = [mapping.get(frame, {}).get('sequence', '') for frame in frames]
    if any(not name for name in names):
        raise ValueError('every frame needs a sequence in export GT manifest')
    sequences = sorted(set(names))
    if len(sequences) < 10:
        raise ValueError('need >=10 sequences; do not infer G1B validity from a smoke export')
    seq_index = {name: i for i, name in enumerate(sequences)}
    covariates = np.zeros((len(sequences), 6), dtype=np.int64)
    parts = {key: [] for key in ('distance', 'lidar', 'error', 'car', 'sequence')}
    coverage = np.zeros((len(sequences), 4, 2), dtype=np.int64)
    # Fixed 1m / 1pixel histogram bins, including explicit overflow; no sampling.
    hist_edges = {'distance': np.arange(0., 202.), 'd_pred': np.arange(0., 202.),
                  'lidar': np.arange(0., 1302.)}
    hist = {group: {key: np.zeros(len(edges), dtype=np.int64) for key, edges in hist_edges.items()}
            for group in ('with_gt', 'without_gt')}
    roi_counts = {group: {'n': 0, 'Car': 0, 'object_roi': 0} for group in hist}
    hashes = {}
    for i, (frame, name) in enumerate(zip(frames, names)):
        path = root / 'virtual_points' / (frame + '.npz')
        record = json.loads((root / 'frames' / (frame + '.json')).read_text(encoding='utf-8'))
        sha = digest(path)
        if sha != record['rows_sha256']:
            raise ValueError('export row checksum failed: ' + frame)
        hashes[frame] = sha
        cluster = seq_index[name]
        with np.load(str(path), allow_pickle=False) as rows:
            mask = (rows['population'] == 1) & rows['is_detector_vp']
            valid = mask & rows['valid_gt'] & ~rows['is_input_observed']
            d = rows['distance'][mask]
            l = rows['nearest_lidar_pixel_dist'][mask]
            depth = rows['d_pred'][mask]
            labelled = valid[mask]
            car = rows['object_class'][mask] == 'Car'
            obj = rows['object_id'][mask] >= 0
            e = rows['signed_error'][valid]
            if (not np.isfinite(d).all() or not np.isfinite(l).all() or
                    not np.isfinite(depth).all() or not np.isfinite(e).all() or
                    (d < 0).any() or (l < 0).any()):
                raise ValueError('invalid exported geometry/residual: ' + frame)
            # Validate residual identity instead of trusting field names alone.
            if not np.allclose(e, rows['d_pred'][valid] - rows['d_gt'][valid], atol=1e-5, rtol=1e-5):
                raise ValueError('signed residual identity failed: ' + frame)
            ids = bin_ids(d, RANGE_EDGES)
            for b in range(4):
                coverage[cluster, b] += [np.count_nonzero(ids == b), np.count_nonzero((ids == b) & labelled)]
            covariates[cluster, :4] += np.bincount(ids[labelled], minlength=4)
            covariates[cluster, 4:] += [np.count_nonzero(car & labelled), len(d)]
            for group, selected in (('with_gt', labelled), ('without_gt', ~labelled)):
                roi_counts[group]['n'] += int(selected.sum())
                roi_counts[group]['Car'] += int(np.count_nonzero(car & selected))
                roi_counts[group]['object_roi'] += int(np.count_nonzero(obj & selected))
                for key, value in (('distance', d), ('d_pred', depth), ('lidar', l)):
                    # searchsorted at integer edges -> [0,1), ... [1301,inf).
                    indices = np.searchsorted(hist_edges[key][1:], value[selected], side='right')
                    hist[group][key] += np.bincount(indices, minlength=len(hist_edges[key]))
            for key, value in (('distance', d[labelled]), ('lidar', l[labelled]),
                               ('error', e), ('car', car[labelled]),
                               ('sequence', np.full(len(e), cluster, dtype=np.int32))):
                parts[key].append(value)
        if (i + 1) % 100 == 0 or i + 1 == len(frames):
            print('load {}/{} (GT-supported Detector VP only retained in RAM)'.format(i + 1, len(frames)), flush=True)
    data = {key: np.concatenate(value) for key, value in parts.items()}
    visibility = {'scope': 'Detector VP; input-supported GT excluded',
                  'histogram_note': 'Exact counts; uniform 1m / 1pixel bins; final bin is overflow.',
                  'histogram_edges': {key: value.tolist() for key, value in hist_edges.items()},
                  'histogram_counts': {group: {key: value.tolist() for key, value in values.items()} for group, values in hist.items()},
                  'roi_counts': roi_counts}
    visibility['feature_summary'] = {}
    for group in hist:
        n = roi_counts[group]['n']
        item = {'Car_roi_fraction': roi_counts[group]['Car'] / float(n) if n else None,
                'object_roi_fraction': roi_counts[group]['object_roi'] / float(n) if n else None}
        for key, counts in hist[group].items():
            quantiles = {}
            for q in (10, 50, 90, 95):
                index = int(np.searchsorted(np.cumsum(counts), counts.sum() * q / 100., side='left')) if n else 0
                quantiles['p' + str(q)] = float(hist_edges[key][index] + .5) if n and index < len(counts) - 1 else None
            item[key] = {'approximate_quantiles_bin_midpoints': quantiles, 'overflow_count': int(counts[-1])}
        visibility['feature_summary'][group] = item
    return config, sequences, covariates, coverage, data, visibility, hashes


def evaluate_models(models, data, selected, sequences):
    d, l, e = (data[key][selected] for key in ('distance', 'lidar', 'error'))
    original_ids = data['sequence'][selected]
    contributing_ids = np.asarray(sequences, dtype=np.int32)
    remap = np.full(int(max(sequences)) + 1, -1, dtype=np.int32)
    remap[contributing_ids] = np.arange(len(sequences))
    cluster = remap[original_ids]
    results, totals, z_plots = {}, {}, {}
    masks = {'overall': np.ones(len(d), dtype=bool)}
    masks.update({name: (d >= lo) & (d < hi) for name, lo, hi in zip(RANGE_NAMES, RANGE_EDGES[:-1], RANGE_EDGES[1:])})
    for name, model in models.items():
        sigma = predict(model, d, l)
        residual = e.astype(np.float64) - bias_predict(model, d)
        results[name], totals[name] = {}, {}
        for range_name, mask in masks.items():
            sufficient = totals_for(residual[mask], sigma[mask], cluster[mask], len(sequences))
            totals[name][range_name] = sufficient
            result = metrics_from_totals(sufficient.sum(axis=0))
            if result['n'] and model['interpretation'] == 'empirical_r68':
                result['r68_coverage_error'] = abs(result['coverage_68'] - .68)
            results[name][range_name] = result
        z = residual / sigma
        bins = np.linspace(-6., 6., 121)
        hist = np.histogram(z, bins)[0]
        z_plots[name] = {'edges': bins.tolist(), 'counts': hist.tolist(),
                         'below': int(np.count_nonzero(z < -6)), 'above': int(np.count_nonzero(z > 6))}
    return results, totals, z_plots


def make_plots(out, diagnostics, test, models, z_hist, residual_hist):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(str(out / name), dpi=150)
        plt.close(fig)
    rows = [r for r in diagnostics if r['partition'] == 'test' and r['scope'] == 'detector']
    fig, ax = plt.subplots(figsize=(7, 4))
    for key in ('mae', 'rmse', 'p68_abs', 'p95_abs'):
        ax.plot(CENTERS, [row.get(key, np.nan) for row in rows], marker='o', label=key)
    ax.set(xlabel='Predicted LiDAR range (m)', ylabel='Camera-z error (m)')
    ax.legend()
    save(fig, 'error_vs_distance.png')
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(CENTERS, [r.get('bias', np.nan) for r in rows], marker='o', label='test empirical bias')
    ax.plot(CENTERS, bias_predict(models['D_std_bias'], CENTERS), label='fit-only bias curve')
    ax.axhline(0, color='gray', linestyle='--')
    ax.set(xlabel='Predicted LiDAR range (m)', ylabel='Signed camera-z bias (m)')
    ax.legend()
    save(fig, 'bias_vs_distance.png')
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], '--', color='gray')
    for name in ('B0_constant', 'B2_distance', 'B3_distance_lidar', 'D_std_bias'):
        if test[name]['overall']['n']:
            ax.plot(NOMINAL, test[name]['overall']['coverage'], marker='o', label=name)
    ax.set(xlabel='Gaussian nominal coverage', ylabel='Test empirical coverage', xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    save(fig, 'calibration_curve.png')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.linspace(-6., 6., 400)
    axes[0].plot(x, np.exp(-x*x/2) / np.sqrt(2*np.pi), '--', color='black', label='N(0,1)')
    for name in ('B0_constant', 'B2_distance', 'B3_distance_lidar', 'D_std_bias'):
        hist = z_hist[name]
        edges = np.asarray(hist['edges'])
        counts = np.asarray(hist['counts'])
        n = test[name]['overall']['n']
        if n:
            axes[0].plot((edges[1:] + edges[:-1]) / 2, counts / (n * np.diff(edges)), label=name)
            axes[1].plot(edges[1:], (hist['below'] + np.cumsum(counts)) / float(n), label=name)
    axes[0].set(xlabel='Standardized residual z', ylabel='Density')
    axes[1].set(xlabel='Standardized residual z', ylabel='Empirical CDF')
    axes[0].legend(fontsize=7)
    save(fig, 'standardized_residual.png')
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for i, ax in enumerate(axes.flat):
        counts = np.asarray(residual_hist[i]['counts'])
        edges = np.asarray(residual_hist[i]['edges'])
        ax.plot((edges[1:] + edges[:-1]) / 2, counts)
        ax.axvline(0, color='gray', linestyle='--')
        ax.set(title='{}-{} m'.format(int(EDGES[i]), int(EDGES[i+1]) if i < 7 else 'inf'), xlabel='Signed error (m)')
    save(fig, 'residual_histograms.png')
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.linspace(0., 100., 501)
    for name in ('B0_constant', 'B1_binned', 'B2_distance', 'R68_distance'):
        ax.plot(x, predict(models[name], x), label=name)
    ax.set(xlabel='Predicted LiDAR range (m)', ylabel='Calibrated scale / r68 (m)')
    ax.legend(fontsize=8)
    save(fig, 'frozen_scale_curves.png')


def run(args):
    if args.bootstrap < 1 or args.min_bin_points < 1 or not np.isfinite(args.scale_floor) or args.scale_floor <= 0:
        raise ValueError('bootstrap, min-bin-points and scale-floor must be positive')
    root, out = args.input_dir.resolve(), args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('use a fresh output directory; existing G1B artifacts are frozen')
    config, sequences, covariates, coverage, data, visibility, hashes = load_data(root)
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads(args.split_file.read_text(encoding='utf-8')) if args.split_file else make_split(sequences, covariates, args.seed)
    validate_split(split, sequences)
    write_json(out / 'split.json', split)
    split_covariates = []
    for part in ('fit', 'calibration', 'test'):
        for seq in split[part]:
            values = covariates[sequences.index(seq)]
            split_covariates.append(dict(partition=part, sequence=seq,
                gt_0_20=int(values[0]), gt_20_40=int(values[1]), gt_40_60=int(values[2]),
                gt_60_plus=int(values[3]), car_gt=int(values[4]), detector_vp=int(values[5])))
    csv_write(out / 'split_covariates.csv', split_covariates)
    partitions, partition_ids = {}, {}
    for part in ('fit', 'calibration', 'test'):
        ids = [sequences.index(name) for name in split[part]]
        partition_ids[part] = ids
        partitions[part] = np.in1d(data['sequence'], ids)
        if not partitions[part].any():
            raise ValueError('partition has no labelled Detector VP: ' + part)
    write_json(out / 'protocol.json', {'input_dir': str(root), 'export_config_sha256': digest(root / 'export_config.json'),
        'row_sha256': hashes, 'seed': args.seed, 'bootstrap': args.bootstrap,
        'min_bin_points': args.min_bin_points, 'scale_floor_raw_m': args.scale_floor,
        'script_sha256': {name: digest(Path(__file__).with_name(name)) for name in ('run_g1b.py', 'calibration_g1b.py', 'metrics.py')},
        'range_coordinate': 'predicted geometry LiDAR Euclidean range', 'residual_coordinate': 'camera-z metres',
        'knots_m': CENTERS.tolist(), 'outside_knots': 'endpoint clamp; no learned extrapolation',
        'fit_rule': 'weighted PAVA on bin second moments; sqrt and linear interpolation; not continuous NLL optimization',
        'cal_rule': 'Gaussian tau=sqrt(mean((residual/raw_scale)^2)); R68 tau=P68(abs(residual)/raw_radius)',
        'test_policy': 'no model selection or parameter updates; B4 in-sample reference separately marked',
        'bootstrap_policy': 'paired point-pooled sequence resampling, conditional on frozen fitted models; no fit uncertainty included; exploratory marginal CIs',
        'warnings': ['G1A explored all sequences; test is held out from calibration fitting, not from prior hypothesis exploration.',
                     'GT is accumulated depth on observable subset; PENet training sequence overlap remains unaudited.',
                     'Car/object annotations are GT 2D box ROIs, not semantic foreground.',
                     'Bias-corrected and Car-specific models are diagnostics, not deployed to the detector.']})
    fit, cal = partitions['fit'], partitions['calibration']
    args_fit = [data[key][mask] for mask in (fit, cal) for key in ('distance', 'error', 'lidar')]
    models, bias = fit_models(*args_fit, min_points=args.min_bin_points, floor=args.scale_floor)
    # Freeze before even computing held-out test metrics.
    write_json(out / 'models.json', {'models': models, 'fit_bias_curve': bias,
        'deployment_candidates': ['B2_distance', 'R68_distance'],
        'prediction_api': 'calibration_g1b.predict(model, lidar_euclidean_range_m, nearest_lidar_pixel_distance)',
        'note': 'Scales are camera-z metres. Ray Euclidean displacement needs the ray coordinate conversion.'})
    car_models = None
    try:
        car_fit, car_cal = fit & data['car'], cal & data['car']
        car_models, _ = fit_models(*[data[key][mask] for mask in (car_fit, car_cal) for key in ('distance', 'error', 'lidar')],
                                  min_points=args.min_bin_points, floor=args.scale_floor)
        write_json(out / 'car_models_diagnostic.json', {'models': car_models, 'not_deployable': 'GT Car ROI is unavailable at inference'})
    except ValueError as error:
        write_json(out / 'car_models_diagnostic.json', {'status': 'INSUFFICIENT', 'reason': str(error)})
    print('Fit/calibration models frozen. Evaluating held-out sequences.', flush=True)
    diagnostics = []
    distance_bins = bin_ids(data['distance'])
    for part, selected in partitions.items():
        for scope, mask in (('detector', selected), ('Car', selected & data['car'])):
            for b in range(8):
                stats = residual_stats(data['error'][mask & (distance_bins == b)])
                diagnostics.append(dict(partition=part, scope=scope, range_bin=b, **stats))
    # Stable columns even for empty bins.
    keys = list(next(row for row in diagnostics if row['n']))
    csv_write(out / 'distance_diagnostics.csv', [{key: row.get(key) for key in keys} for row in diagnostics])
    test, totals, z_hist = evaluate_models(models, data, partitions['test'], partition_ids['test'])
    car_test, _, _ = evaluate_models(models, data, partitions['test'] & data['car'], partition_ids['test'])
    car_fitted_test = evaluate_models(car_models, data, partitions['test'] & data['car'], partition_ids['test'])[0] if car_models else None
    per_seq = []
    for name in models:
        for r in ('overall',) + RANGE_NAMES:
            for i, seq in enumerate(split['test']):
                result = metrics_from_totals(totals[name][r][i])
                per_seq.append({'model': name, 'range': r, 'sequence': seq, 'n': result['n'],
                                'nll': result.get('nll'), 'coverage_68': result.get('coverage_68'),
                                'coverage_95': result.get('coverage_95'), 'calibration_error': result.get('gaussian_calibration_error')})
    csv_write(out / 'per_sequence_test.csv', per_seq)
    sequence_curves = []
    for seq in split['test']:
        selected = data['sequence'] == sequences.index(seq)
        for scope, mask in (('detector', selected), ('Car', selected & data['car'])):
            for b in range(8):
                stats = residual_stats(data['error'][mask & (distance_bins == b)])
                sequence_curves.append(dict(sequence=seq, scope=scope, range_bin=b, **stats))
    seq_keys = list(next(row for row in sequence_curves if row['n']))
    csv_write(out / 'per_sequence_error_curves.csv', [{key: row.get(key) for key in seq_keys} for row in sequence_curves])
    comparisons = {}
    for candidate, baseline in (('B2_distance', 'B0_constant'), ('B3_distance_lidar', 'B2_distance')):
        comparisons[candidate + '_minus_' + baseline] = {r: paired_bootstrap(totals[candidate][r], totals[baseline][r], args.bootstrap, args.seed)
                                                        for r in ('overall',) + RANGE_NAMES}
    visibility['by_partition_range'] = []
    for part, ids in partition_ids.items():
        counts = coverage[ids].sum(axis=0)
        for i, name in enumerate(RANGE_NAMES):
            n, labelled = map(int, counts[i])
            visibility['by_partition_range'].append({'partition': part, 'range': name, 'detector_vp': n,
                                                      'with_gt': labelled, 'coverage': labelled / float(n) if n else None})
    write_json(out / 'gt_visibility.json', visibility)
    csv_write(out / 'gt_coverage.csv', visibility['by_partition_range'])
    td, te = data['distance'][partitions['test']], data['error'][partitions['test']]
    # B4 uses test labels; separately saved and never enters comparisons/models.
    oracle = {'id': 'B4_test_bin_reference', 'kind': 'binned', 'interpretation': 'gaussian_surrogate',
              'floor_m': args.scale_floor, 'tau': 1., 'bias_curve': None}
    oracle.update(curve(td, te, 'rmse', 1, args.scale_floor, False))
    reference = evaluate_models({'B4': oracle}, data, partitions['test'], partition_ids['test'])[0]
    far = data['distance'] >= 60.
    print('60m+ exploratory pooled-point AUSE sequence bootstrap (all sequences).', flush=True)
    far_rank = ranking_bootstrap(np.abs(data['error'][far]),
        {'distance': data['distance'][far], 'nearest_lidar_pixel_dist': data['lidar'][far]},
        data['sequence'][far], len(sequences), args.bootstrap, args.seed)
    draws = far_rank.pop('draws', {})
    csv_write(out / 'far_ause_bootstrap_draws.csv', [{'repeat': i, 'lidar_minus_distance': value}
               for i, value in enumerate(draws.get('nearest_lidar_pixel_dist', []))])
    summary = {'status': 'COMPLETE', 'decision': 'REVIEW_REQUIRED',
               'num_frames': len(config['frame_ids']), 'num_sequences': len(sequences),
               'split_counts': {part: len(split[part]) for part in partitions},
               'point_counts': {part: int(mask.sum()) for part, mask in partitions.items()},
               'nominal_multipliers': MULTIPLIERS.tolist(), 'gaussian_nominal_coverage': NOMINAL.tolist(),
               'test': test, 'car_test_unified_models': car_test, 'car_test_separate_fit_diagnostic': car_fitted_test,
               'paired_test_bootstrap': comparisons, 'far_ranking_exploratory_all_sequences': far_rank,
               'B4_in_sample_reference_not_generalization': reference,
               'interpretation': 'Gaussian NLL is a surrogate; R68 is an empirical radius. No automatic Strong GO from unspecified practical thresholds.'}
    table = []
    for name, ranges in test.items():
        for r, result in ranges.items():
            table.append({'model': name, 'range': r, 'center': models[name]['center'],
                          'interpretation': models[name]['interpretation'], 'n': result['n'],
                          'nll': result.get('nll'), 'coverage_68': result.get('coverage_68'),
                          'coverage_95': result.get('coverage_95'), 'calibration_error': result.get('gaussian_calibration_error'),
                          'r68_coverage_error': result.get('r68_coverage_error')})
    csv_write(out / 'test_metrics.csv', table)
    residual_hist = []
    bins = np.linspace(-10., 10., 201)
    for b in range(8):
        e = te[bin_ids(td) == b]
        residual_hist.append({'edges': bins.tolist(), 'counts': np.histogram(e, bins)[0].tolist(),
                              'below': int(np.count_nonzero(e < -10)), 'above': int(np.count_nonzero(e > 10))})
    write_json(out / 'distribution_histograms.json', {'test_z': z_hist, 'test_signed_residual_by_range': residual_hist})
    make_plots(out / 'figures', diagnostics, test, models, z_hist, residual_hist)
    lines = ['# G1B-D', '', 'Decision: REVIEW_REQUIRED. Models are frozen before held-out evaluation.', '',
             'Sequences fit/cal/test: {}/{}/{}.'.format(*[len(split[p]) for p in ('fit', 'calibration', 'test')]), '',
             '| Model | NLL | 1-scale coverage | 1.96-scale coverage | Gaussian calibration error |',
             '|---|---:|---:|---:|---:|']
    for name, ranges in test.items():
        r = ranges['overall']
        lines.append('| {} | {:.6g} | {:.4f} | {:.4f} | {:.4f} |'.format(name, r['nll'], r['coverage_68'], r['coverage_95'], r['gaussian_calibration_error']))
    lines += ['', 'B0/B1/B2/B3 and R68 keep the original prediction center. D_std_bias/D_mad_bias are corrected-center diagnostics.',
              'R68 is calibrated to 68% only; other Gaussian nominal coverages and its NLL are descriptive surrogate comparisons.',
              'Check paired_test_bootstrap, per_sequence_test.csv and each far-range coverage before approving S0.',
              'B4 uses test labels and is an in-sample reference, not a deployed model or guaranteed upper bound.',
              'LiDAR distance is in image pixels; its extension activates only above 60m. Endpoints of distance curves clamp.',
              'Calibration is conditional on GT visibility. The all-sequence far AUSE test is post-selection exploration.',
              'Prior G1A explored every sequence; PENet training overlap remains unaudited. Car/object regions are GT 2D box ROIs.',
              'This experiment does not establish detector AP improvement or validate ray quadrature.', '']
    (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    write_json(out / 'summary.json', summary)
    print('COMPLETE: ' + str(out / 'summary.json'), flush=True)
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--split-file', type=Path, help='Reuse an explicitly frozen sequence split')
    p.add_argument('--seed', type=int, default=1024)
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--min-bin-points', type=int, default=100)
    p.add_argument('--scale-floor', type=float, default=.01)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
