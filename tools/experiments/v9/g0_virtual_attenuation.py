"""Pure-NumPy analysis for the G0 virtual-feature attenuation oracle."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ALPHAS = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
HARM_THRESHOLD = 0.005
UTILITY_THRESHOLD = 0.005
SUPPORT_AUC_GATE = 0.57
ORACLE_GAIN_GATE = 0.005
HARMED_BENEFIT_RATE_GATE = 0.20
HARMED_SEPARATION_GATE = 0.005
BENEFICIAL_DAMAGE_RATE_CEILING = 0.20


def _rankdata(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind='mergesort')
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def spearman(values, targets):
    values, targets = np.asarray(values), np.asarray(targets)
    valid = np.isfinite(values) & np.isfinite(targets)
    if valid.sum() < 3:
        return None
    x, y = _rankdata(values[valid]), _rankdata(targets[valid])
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def binary_auc(labels, scores):
    labels, scores = np.asarray(labels, dtype=bool), np.asarray(scores)
    valid = np.isfinite(scores)
    labels, scores = labels[valid], scores[valid]
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if not positives or not negatives:
        return None
    ranks = _rankdata(scores)
    auc = (ranks[labels].sum() - positives * (positives + 1) / 2.0)
    return float(auc / (positives * negatives))


def flattened_matched(data):
    mask = np.asarray(data['valid'], dtype=bool) & np.asarray(data['matched'], dtype=bool)
    features = np.asarray(data['geometry_features'], dtype=np.float64)[mask]
    feature_names = [str(value) for value in data['geometry_feature_names']]
    feature_map = {name: features[:, index] for index, name in enumerate(feature_names)}
    lidar = np.expm1(feature_map['log1p_lidar_count'])
    virtual = np.expm1(feature_map['log1p_virtual_count'])
    road = np.expm1(feature_map['log1p_road_local_point_count'])
    feature_map.update({
        'lidar_count': lidar,
        'virtual_count': virtual,
        'road_local_count': road,
        'vp_lidar_ratio': (virtual + 1.0) / (lidar + 1.0),
        'distance': np.asarray(data['distance'], dtype=np.float64)[mask],
    })
    return {
        'mask': mask,
        'iou': np.asarray(data['iou_by_alpha'], dtype=np.float64)[mask],
        'xy_error': np.asarray(data['xy_error_by_alpha'], dtype=np.float64)[mask],
        'gain': np.asarray(data['fusion_pxy_gain'], dtype=np.float64)[mask],
        'difficulty': np.asarray(data['difficulty'], dtype=np.int64)[mask],
        'features': feature_map,
    }


def choose_optimal_alpha(iou, alphas=ALPHAS):
    """Choose max-IoU alpha; exact/near ties conservatively prefer larger alpha."""
    iou = np.asarray(iou, dtype=np.float64)
    adjusted = iou + np.asarray(alphas, dtype=np.float64)[None, :] * 1e-10
    indices = np.argmax(adjusted, axis=1)
    return indices, np.asarray(alphas)[indices]


def mean_or_none(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.mean(values)) if len(values) else None


def group_response_rows(flat, alphas=ALPHAS):
    gain, distance = flat['gain'], flat['features']['distance']
    groups = {
        'harmed': gain > HARM_THRESHOLD,
        'beneficial': gain < -HARM_THRESHOLD,
        'neutral': np.abs(gain) <= HARM_THRESHOLD,
        '45m+': distance >= 45.0,
        'all_matched': np.ones(len(gain), dtype=bool),
    }
    rows = []
    for name, mask in groups.items():
        row = {'group': name, 'count': int(mask.sum())}
        # Report in the requested baseline-to-strong-attenuation order.
        for index in reversed(range(len(alphas))):
            alpha = alphas[index]
            row['iou_alpha_%s' % str(alpha).replace('.', '_')] = mean_or_none(
                flat['iou'][mask, index])
            row['xy_error_alpha_%s' % str(alpha).replace('.', '_')] = mean_or_none(
                flat['xy_error'][mask, index])
        rows.append(row)
    return rows


def support_bin_rows(flat, optimal_alpha):
    lidar = flat['features']['lidar_count']
    finite = np.isfinite(lidar)
    # np.quantile is unavailable in the project's pinned NumPy 1.14.
    edges = np.percentile(lidar[finite], [25.0, 50.0, 75.0])
    labels = ('very_low', 'low', 'medium', 'high')
    bins = np.searchsorted(edges, lidar, side='right')
    rows = []
    for index, label in enumerate(labels):
        mask = finite & (bins == index)
        rows.append({
            'support_bin': label, 'count': int(mask.sum()),
            'lidar_count_min': (float(np.min(lidar[mask])) if mask.any() else None),
            'lidar_count_max': (float(np.max(lidar[mask])) if mask.any() else None),
            'mean_optimal_alpha': mean_or_none(optimal_alpha[mask]),
            'attenuation_rate': (float(np.mean(optimal_alpha[mask] < 1.0))
                                 if mask.any() else None),
        })
    return rows


def support_association_rows(flat, optimal_alpha, should_attenuate):
    selected = (
        'lidar_count', 'virtual_count', 'road_local_count',
        'road_nearest_point_xy_distance_m', 'vp_lidar_ratio', 'distance',
    )
    rows = []
    for name in selected:
        values = flat['features'][name]
        corr = spearman(values, optimal_alpha)
        auc = binary_auc(should_attenuate, values)
        rows.append({
            'feature': name, 'spearman_vs_optimal_alpha': corr,
            'auc_should_attenuate': auc,
            'direction_free_auc': (None if auc is None else max(auc, 1.0 - auc)),
            'finite_count': int(np.isfinite(values).sum()),
        })
    return rows


def headroom_metrics(flat, optimal_indices, optimal_alpha):
    iou, xy = flat['iou'], flat['xy_error']
    baseline_index = int(np.flatnonzero(np.isclose(ALPHAS, 1.0))[0])
    nonunit = np.flatnonzero(ALPHAS < 1.0)
    baseline_iou = iou[:, baseline_index]
    best_nonunit_iou = np.max(iou[:, nonunit], axis=1)
    nonunit_gain = best_nonunit_iou - baseline_iou
    oracle_iou = iou[np.arange(len(iou)), optimal_indices]
    oracle_xy = xy[np.arange(len(xy)), optimal_indices]
    baseline_xy = xy[:, baseline_index]
    harmed = flat['gain'] > HARM_THRESHOLD
    beneficial = flat['gain'] < -HARM_THRESHOLD
    should = nonunit_gain > UTILITY_THRESHOLD
    metrics = {
        'matched_count': len(iou),
        'attenuation_benefit_rate': float(np.mean(should)),
        'harmed_count': int(harmed.sum()),
        'harmed_benefit_rate': (float(np.mean(should[harmed])) if harmed.any() else None),
        'beneficial_count': int(beneficial.sum()),
        'beneficial_nonunit_damage_rate': (
            float(np.mean(nonunit_gain[beneficial] < -UTILITY_THRESHOLD))
            if beneficial.any() else None),
        'mean_oracle_iou_gain': float(np.mean(oracle_iou - baseline_iou)),
        'mean_harmed_best_nonunit_gain': mean_or_none(nonunit_gain[harmed]),
        'mean_beneficial_best_nonunit_gain': mean_or_none(nonunit_gain[beneficial]),
        'mean_oracle_xy_error_reduction_m': float(np.mean(baseline_xy - oracle_xy)),
        'optimal_alpha_mean': float(np.mean(optimal_alpha)),
        'optimal_alpha_counts': {
            str(alpha): int(np.sum(np.isclose(optimal_alpha, alpha))) for alpha in ALPHAS
        },
    }
    for threshold in (0.5, 0.7):
        label = str(threshold).replace('.', '_')
        metrics['rescue_%s_count' % label] = int(np.sum(
            (baseline_iou < threshold) & (oracle_iou >= threshold)))
        # Oracle includes alpha=1, so this should be zero and acts as an audit.
        metrics['damage_%s_count' % label] = int(np.sum(
            (baseline_iou >= threshold) & (oracle_iou < threshold)))
    return metrics, should


def analyze_export(data, seed):
    alphas = np.asarray(data['alphas'], dtype=np.float64)
    if not np.allclose(alphas, ALPHAS):
        raise ValueError('G0 alpha grid changed: %s' % alphas.tolist())
    flat = flattened_matched(data)
    optimal_indices, optimal_alpha = choose_optimal_alpha(flat['iou'], alphas)
    metrics, should = headroom_metrics(flat, optimal_indices, optimal_alpha)
    associations = support_association_rows(flat, optimal_alpha, should)
    geometry_names = {'lidar_count', 'road_local_count',
                      'road_nearest_point_xy_distance_m', 'vp_lidar_ratio'}
    geometry_auc = [row['direction_free_auc'] for row in associations
                    if row['feature'] in geometry_names
                    and row['direction_free_auc'] is not None]
    harmed_separation = (
        None if metrics['mean_harmed_best_nonunit_gain'] is None
        or metrics['mean_beneficial_best_nonunit_gain'] is None
        else metrics['mean_harmed_best_nonunit_gain']
        - metrics['mean_beneficial_best_nonunit_gain']
    )
    beneficial_damage_ok = (
        metrics['beneficial_nonunit_damage_rate'] is not None
        and metrics['beneficial_nonunit_damage_rate'] <= BENEFICIAL_DAMAGE_RATE_CEILING
    )
    per_seed_go = (
        metrics['harmed_benefit_rate'] is not None
        and metrics['harmed_benefit_rate'] >= HARMED_BENEFIT_RATE_GATE
        and metrics['mean_oracle_iou_gain'] >= ORACLE_GAIN_GATE
        and harmed_separation is not None
        and harmed_separation >= HARMED_SEPARATION_GATE
        and beneficial_damage_ok
        and bool(geometry_auc) and max(geometry_auc) >= SUPPORT_AUC_GATE
    )
    full_export = len(np.asarray(data['frame_id'])) == 3769
    return {
        'seed': int(seed), 'status': 'complete' if full_export else 'smoke_only',
        'response_by_group': group_response_rows(flat, alphas),
        'support_bins': support_bin_rows(flat, optimal_alpha),
        'support_associations': associations,
        'headroom': metrics,
        'decision': ('GO' if per_seed_go else 'NO_GO') if full_export else 'SMOKE_ONLY',
        'decision_checks': {
            'harmed_benefit_rate_at_least_0_20': (
                metrics['harmed_benefit_rate'] is not None
                and metrics['harmed_benefit_rate'] >= HARMED_BENEFIT_RATE_GATE),
            'mean_oracle_iou_gain_at_least_0_005': (
                metrics['mean_oracle_iou_gain'] >= ORACLE_GAIN_GATE),
            'harmed_minus_beneficial_gain_at_least_0_005': (
                harmed_separation is not None
                and harmed_separation >= HARMED_SEPARATION_GATE),
            'beneficial_damage_rate_at_most_0_20': beneficial_damage_ok,
            'geometry_support_direction_free_auc_at_least_0_57': (
                bool(geometry_auc) and max(geometry_auc) >= SUPPORT_AUC_GATE),
        },
    }


def cross_seed_decision(seed_results):
    if len(seed_results) != 2:
        return {'decision': 'INCOMPLETE', 'reason': 'exactly two seeds required'}
    if any(result['status'] != 'complete' for result in seed_results):
        return {'decision': 'INCOMPLETE', 'reason': 'full 3769-frame exports required'}
    association_maps = {
        result['seed']: {row['feature']: row for row in result['support_associations']}
        for result in seed_results
    }
    seeds = sorted(association_maps)
    stable = []
    for feature in association_maps[seeds[0]]:
        first = association_maps[seeds[0]][feature]
        second = association_maps[seeds[1]][feature]
        correlations = (first['spearman_vs_optimal_alpha'],
                        second['spearman_vs_optimal_alpha'])
        aucs = (first['direction_free_auc'], second['direction_free_auc'])
        sign_stable = (None not in correlations
                       and correlations[0] * correlations[1] > 0)
        passes = (sign_stable and None not in aucs
                  and min(aucs) >= SUPPORT_AUC_GATE)
        stable.append({'feature': feature, 'sign_stable': sign_stable,
                       'direction_free_auc_by_seed': list(aucs),
                       'passes': passes})
    geometry = {'lidar_count', 'road_local_count',
                'road_nearest_point_xy_distance_m', 'vp_lidar_ratio'}
    stable_geometry = any(row['passes'] and row['feature'] in geometry for row in stable)
    go = all(result['decision'] == 'GO' for result in seed_results) and stable_geometry
    return {'decision': 'GO' if go else 'NO_GO',
            'both_seeds_pass_individual_gate': all(
                result['decision'] == 'GO' for result in seed_results),
            'stable_geometry_support_feature_exists': stable_geometry,
            'feature_stability': stable}


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def headroom_rows(metrics):
    rows = []
    for name in (
            'attenuation_benefit_rate', 'harmed_benefit_rate',
            'beneficial_nonunit_damage_rate', 'mean_oracle_iou_gain',
            'mean_oracle_xy_error_reduction_m', 'rescue_0_5_count',
            'damage_0_5_count', 'rescue_0_7_count', 'damage_0_7_count'):
        rows.append({'metric': name, 'value': metrics[name]})
    return rows


def render_report(summary):
    lines = [
        '# G0 Virtual Feature Attenuation Oracle', '',
        '最终判定：**%s**' % summary['cross_seed']['decision'], '',
        '本报告只包含冻结推理干预；没有训练或修改 VirConv 权重。', '',
    ]
    for result in summary['seeds']:
        lines.extend([
            '## Seed %d' % result['seed'], '',
            '单 seed 判定：**%s**' % result['decision'], '',
            '- 表 1：`seed%d/response_by_group.csv`' % result['seed'],
            '- 表 2：`seed%d/support_bins.csv`' % result['seed'],
            '- 表 3：`seed%d/support_associations.csv`' % result['seed'],
            '- 表 4：`seed%d/headroom_metrics.csv`' % result['seed'], '',
        ])
    return '\n'.join(lines)


def load_export(path):
    with np.load(str(path), allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def attach_geometry(data, geometry_path, export_path):
    geometry = load_export(geometry_path)
    required = {'frame_id', 'valid', 'processed_frame', 'features',
                'feature_names', 'proposal_npz_sha256'}
    missing = required.difference(geometry)
    if missing:
        raise ValueError('geometry sidecar is missing: %s' % sorted(missing))
    if str(geometry['proposal_npz_sha256']) != sha256_file(export_path):
        raise ValueError('geometry sidecar was not built from this G0 export')
    if not np.array_equal(data['frame_id'], geometry['frame_id']):
        raise ValueError('G0 and geometry frame order differs')
    if not np.array_equal(data['valid'], geometry['valid']):
        raise ValueError('G0 and geometry valid masks differ')
    if not np.all(geometry['processed_frame']):
        raise ValueError('geometry sidecar contains unprocessed frames')
    data['geometry_features'] = geometry['features']
    data['geometry_feature_names'] = geometry['feature_names']
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', action='append', required=True,
                        help='seed=path/to/g0_export.npz; provide both seeds')
    parser.add_argument('--geometry', action='append', required=True,
                        help='seed=path/to/all_proposal_geometry.npz')
    parser.add_argument('--output_dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    geometry_paths = {}
    for value in args.geometry:
        seed_text, path_text = value.split('=', 1)
        geometry_paths[int(seed_text)] = Path(path_text)
    seed_results = []
    for value in args.input:
        seed_text, path_text = value.split('=', 1)
        seed = int(seed_text)
        if seed not in geometry_paths:
            raise ValueError('missing --geometry for seed %d' % seed)
        export_path = Path(path_text)
        data = attach_geometry(
            load_export(export_path), geometry_paths[seed], export_path)
        result = analyze_export(data, seed)
        seed_results.append(result)
        seed_dir = args.output_dir / ('seed%d' % result['seed'])
        seed_dir.mkdir()
        (seed_dir / 'summary.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        write_csv(seed_dir / 'response_by_group.csv', result['response_by_group'])
        write_csv(seed_dir / 'support_bins.csv', result['support_bins'])
        write_csv(seed_dir / 'support_associations.csv', result['support_associations'])
        write_csv(seed_dir / 'headroom_metrics.csv', headroom_rows(result['headroom']))
    cross = cross_seed_decision(seed_results)
    summary = {'status': 'complete', 'experiment': 'G0_virtual_feature_attenuation',
               'alpha_grid': ALPHAS.tolist(), 'seeds': seed_results,
               'cross_seed': cross}
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output_dir / 'report.md').write_text(
        render_report(summary), encoding='utf-8')
    print(json.dumps({'status': 'complete',
                      'decision': cross['decision']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
