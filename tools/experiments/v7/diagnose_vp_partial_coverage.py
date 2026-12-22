"""VP-GP-P0.2: frozen virtual-point partial-coverage diagnosis.

The script reads existing proposal exports and pre-StVD ``velodyne_depth``
points.  It never runs or changes the detector.  All VP selection uses a 1.2x
initial proposal, matching VP-GP-P0 and avoiding Fusion/P-box leakage.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .diagnose_vp_geometry_distortion import (
    group_name, load_export, local_coordinates, parse_seed_bundle,
    scaled_box_mask,
)
from .screen_road_cues import binary_auc, distance_slice, source_masks


FEATURE_NAMES = (
    'vp_count',
    'vp_cover_u',
    'vp_cover_v',
    'vp_grid_coverage',
    'vp_bias_u',
    'vp_bias_v',
    'vp_bias_xy',
    'vp_lr_asymmetry',
    'vp_fb_asymmetry',
)

DISTANCE_SLICES = ('0-15m', '15-30m', '30-45m', '45m+')


def coverage_features(points, initial_box, grid_size=4):
    """Calculate the preregistered features from VP inside a 1.2x box."""
    inside = scaled_box_mask(points[:, :3], initial_box, 1.2)
    virtual_source, _ = source_masks(points)
    virtual_xyz = np.asarray(points[inside & virtual_source, :3], dtype=np.float64)
    count = len(virtual_xyz)
    if not count:
        return {
            'vp_count': 0,
            'vp_cover_u': 0.0,
            'vp_cover_v': 0.0,
            'vp_grid_coverage': 0.0,
            'vp_bias_u': float('nan'),
            'vp_bias_v': float('nan'),
            'vp_bias_xy': float('nan'),
            'vp_lr_asymmetry': float('nan'),
            'vp_fb_asymmetry': float('nan'),
        }
    local = local_coordinates(virtual_xyz, initial_box)
    length, width = np.asarray(initial_box[3:5], dtype=np.float64)
    normalized_u = local[:, 0] / length
    normalized_v = local[:, 1] / width
    cover_u = float(normalized_u.max() - normalized_u.min())
    cover_v = float(normalized_v.max() - normalized_v.min())
    bias_u = abs(float(normalized_u.mean()))
    bias_v = abs(float(normalized_v.mean()))

    # The canonical grid spans the same [-0.6, 0.6] normalized 1.2x region.
    grid_u = np.floor((normalized_u + 0.6) / 1.2 * grid_size).astype(np.int64)
    grid_v = np.floor((normalized_v + 0.6) / 1.2 * grid_size).astype(np.int64)
    grid_u = np.clip(grid_u, 0, grid_size - 1)
    grid_v = np.clip(grid_v, 0, grid_size - 1)
    occupied = len(set(zip(grid_u.tolist(), grid_v.tolist())))

    left = int(np.count_nonzero(normalized_v >= 0))
    right = count - left
    front = int(np.count_nonzero(normalized_u >= 0))
    rear = count - front
    return {
        'vp_count': int(count),
        'vp_cover_u': cover_u,
        'vp_cover_v': cover_v,
        'vp_grid_coverage': float(occupied) / (grid_size * grid_size),
        'vp_bias_u': bias_u,
        'vp_bias_v': bias_v,
        'vp_bias_xy': float(np.hypot(bias_u, bias_v)),
        'vp_lr_asymmetry': abs(left - right) / float(count),
        'vp_fb_asymmetry': abs(front - rear) / float(count),
    }


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    if int(finite.sum()) < 3:
        return float('nan')
    from scipy.stats import spearmanr
    return float(spearmanr(x[finite], y[finite])[0])


def feature_summary(rows, feature, threshold):
    values = np.asarray([row[feature] for row in rows], dtype=np.float64)
    gains = np.asarray([row['xy_gain'] for row in rows], dtype=np.float64)
    finite = np.isfinite(values) & np.isfinite(gains)
    harmed = finite & (gains > threshold)
    beneficial = finite & (gains < -threshold)
    compare = harmed | beneficial
    auc = (binary_auc(values[compare], harmed[compare])
           if harmed.sum() and beneficial.sum() else float('nan'))
    result = {
        'feature': feature,
        'threshold': threshold,
        'finite_count': int(finite.sum()),
        'harmed_count': int(harmed.sum()),
        'beneficial_count': int(beneficial.sum()),
        'auc_higher_predicts_harm': float(auc),
        'direction_free_auc': (float(max(auc, 1.0 - auc))
                               if np.isfinite(auc) else float('nan')),
        'direction': (('higher_is_harmful' if auc >= 0.5 else 'lower_is_harmful')
                      if np.isfinite(auc) else 'insufficient_data'),
        'spearman_with_xy_gain': spearman(values, gains),
    }
    for label, mask in (('harmed', harmed),
                        ('neutral', finite & (np.abs(gains) <= threshold)),
                        ('beneficial', beneficial)):
        group = values[mask]
        result[label + '_median'] = (float(np.median(group))
                                     if len(group) else float('nan'))
        result[label + '_q25'] = (float(np.percentile(group, 25))
                                  if len(group) else float('nan'))
        result[label + '_q75'] = (float(np.percentile(group, 75))
                                  if len(group) else float('nan'))
    return result


def quintile_rows(rows, seed_name, distance_label, feature, threshold):
    selected = [row for row in rows if np.isfinite(row[feature])]
    selected.sort(key=lambda row: row[feature])
    output = []
    if not selected:
        return output
    for quintile, indices in enumerate(np.array_split(np.arange(len(selected)), 5), 1):
        subset = [selected[int(index)] for index in indices]
        values = np.asarray([row[feature] for row in subset], dtype=np.float64)
        gains = np.asarray([row['xy_gain'] for row in subset], dtype=np.float64)
        output.append({
            'seed_name': seed_name,
            'distance_slice': distance_label,
            'feature': feature,
            'quintile': quintile,
            'proposal_count': len(subset),
            'feature_min': float(values.min()),
            'feature_median': float(np.median(values)),
            'feature_max': float(values.max()),
            'harmed_rate': float(np.mean(gains > threshold)),
            'median_xy_gain': float(np.median(gains)),
        })
    return output


def chain_summary(rows, seed_name, distance_label):
    count = [row['vp_count'] for row in rows]
    grid = [row['vp_grid_coverage'] for row in rows]
    bias = [row['vp_bias_xy'] for row in rows]
    lr = [row['vp_lr_asymmetry'] for row in rows]
    fb = [row['vp_fb_asymmetry'] for row in rows]
    gain = [row['xy_gain'] for row in rows]
    count_grid = spearman(count, grid)
    grid_bias = spearman(grid, bias)
    bias_gain = spearman(bias, gain)
    return {
        'seed_name': seed_name,
        'distance_slice': distance_label,
        'proposal_count': len(rows),
        'rho_count_to_grid_coverage': count_grid,
        'rho_grid_coverage_to_bias_xy': grid_bias,
        'rho_grid_coverage_to_lr_asymmetry': spearman(grid, lr),
        'rho_grid_coverage_to_fb_asymmetry': spearman(grid, fb),
        'rho_bias_xy_to_xy_gain': bias_gain,
        'rho_lr_asymmetry_to_xy_gain': spearman(lr, gain),
        'rho_fb_asymmetry_to_xy_gain': spearman(fb, gain),
        'expected_chain_signs_hold': bool(
            np.isfinite(count_grid) and count_grid > 0
            and np.isfinite(grid_bias) and grid_bias < 0
            and np.isfinite(bias_gain) and bias_gain > 0),
    }


def analyze(rows, threshold, severe_threshold):
    seed_names = list(dict.fromkeys(row['seed_name'] for row in rows))
    summaries, distance_summaries, quintiles, chains = [], [], [], []
    for seed_name in seed_names:
        seed_rows = [row for row in rows if row['seed_name'] == seed_name]
        severe_map = {feature: feature_summary(seed_rows, feature, severe_threshold)
                      for feature in FEATURE_NAMES}
        for feature in FEATURE_NAMES:
            item = feature_summary(seed_rows, feature, threshold)
            item['seed_name'] = seed_name
            item['severe_direction_free_auc'] = severe_map[feature]['direction_free_auc']
            q = quintile_rows(seed_rows, seed_name, 'all', feature, threshold)
            item['quintile_harmed_rate_spearman'] = spearman(
                [row['quintile'] for row in q], [row['harmed_rate'] for row in q])
            summaries.append(item)
            quintiles.extend(q)
        chains.append(chain_summary(seed_rows, seed_name, 'all'))
        for label in DISTANCE_SLICES:
            subset = [row for row in seed_rows if row['distance_slice'] == label]
            chains.append(chain_summary(subset, seed_name, label))
            for feature in FEATURE_NAMES:
                item = feature_summary(subset, feature, threshold)
                item.update({'seed_name': seed_name, 'distance_slice': label,
                             'object_count': len(subset)})
                q = quintile_rows(subset, seed_name, label, feature, threshold)
                item['quintile_harmed_rate_spearman'] = spearman(
                    [row['quintile'] for row in q], [row['harmed_rate'] for row in q])
                distance_summaries.append(item)
                quintiles.extend(q)
    return seed_names, summaries, distance_summaries, quintiles, chains


def build_gate(feature_rows, distance_rows, seed_names):
    feature_index = {(row['seed_name'], row['feature']): row for row in feature_rows}
    distance_index = {(row['seed_name'], row['distance_slice'], row['feature']): row
                      for row in distance_rows}
    output = []
    for feature in FEATURE_NAMES:
        seed_rows = [feature_index[(seed, feature)] for seed in seed_names]
        baseline_rows = [feature_index[(seed, 'vp_count')] for seed in seed_names]
        directions = [row['direction'] for row in seed_rows]
        direction_consistent = len(set(directions)) == 1 and directions[0] != 'insufficient_data'
        sign = 1.0 if directions[0] == 'higher_is_harmful' else -1.0
        far_trend = True
        for seed in seed_names:
            for label in ('30-45m', '45m+'):
                row = distance_index[(seed, label, feature)]
                far_trend = (far_trend and np.isfinite(row['auc_higher_predicts_harm'])
                             and sign * (row['auc_higher_predicts_harm'] - 0.5) > 0
                             and np.isfinite(row['quintile_harmed_rate_spearman'])
                             and sign * row['quintile_harmed_rate_spearman'] >= 0.7)
        auc_gate = all(row['direction_free_auc'] >= 0.60 for row in seed_rows)
        severe_gate = (min(row['severe_direction_free_auc'] for row in seed_rows) >= 0.60
                       and max(row['severe_direction_free_auc'] for row in seed_rows) >= 0.65)
        monotonic = all(sign * row['quintile_harmed_rate_spearman'] >= 0.7
                        for row in seed_rows)
        stronger = all(row['direction_free_auc'] > baseline['direction_free_auc']
                       for row, baseline in zip(seed_rows, baseline_rows))
        passes = all((direction_consistent, auc_gate, severe_gate,
                      far_trend, monotonic, stronger))
        output.append({
            'feature': feature,
            seed_names[0] + '_auc_star': seed_rows[0]['direction_free_auc'],
            seed_names[1] + '_auc_star': seed_rows[1]['direction_free_auc'],
            seed_names[0] + '_severe_auc_star': seed_rows[0]['severe_direction_free_auc'],
            seed_names[1] + '_severe_auc_star': seed_rows[1]['severe_direction_free_auc'],
            'direction': directions[0] if direction_consistent else 'inconsistent',
            'direction_consistent': bool(direction_consistent),
            'far_distance_trend': bool(far_trend),
            'overall_quintile_monotonic': bool(monotonic),
            'stronger_than_vp_count_both_seeds': bool(stronger),
            'passes_p02_gate': bool(passes),
        })
    return output


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(summary, gates, chains, path):
    seed_names = summary['seed_names']
    lines = [
        '# VP-GP-P0.2 partial-coverage diagnosis', '',
        '- Frozen detector; 1.2x initial-proposal VP selection.',
        '- Primary H/B threshold: 0.01; severe threshold: 0.03.',
        '- A new cue must outperform vp_count in both seeds to pass.', '',
        '| Feature | Seed A AUC* | Seed B AUC* | Direction | Far trend | > count | Gate |',
        '|---|---:|---:|---|---|---|---|',
    ]
    for row in gates:
        lines.append('| {feature} | {a:.4f} | {b:.4f} | {direction} | {far} | {stronger} | {gate} |'.format(
            feature=row['feature'], a=row[seed_names[0] + '_auc_star'],
            b=row[seed_names[1] + '_auc_star'], direction=row['direction'],
            far=row['far_distance_trend'],
            stronger=row['stronger_than_vp_count_both_seeds'],
            gate=row['passes_p02_gate']))
    lines.extend(['', '## Mechanism chain', '',
                  '| Seed | Distance | count->coverage | coverage->bias | bias->gain | Signs hold |',
                  '|---|---|---:|---:|---:|---|'])
    for row in chains:
        lines.append('| {seed_name} | {distance_slice} | {rho_count_to_grid_coverage:.4f} | {rho_grid_coverage_to_bias_xy:.4f} | {rho_bias_xy_to_xy_gain:.4f} | {expected_chain_signs_hold} |'.format(**row))
    lines.extend(['', 'Passed new features: ' + (
        ', '.join(summary['passed_new_features'])
        if summary['passed_new_features'] else 'none'),
        '', 'This is association evidence, not proof of a causal mediation chain.'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed_bundle', action='append', type=parse_seed_bundle,
                        required=True, help='Repeat twice: NAME=PROPOSALS_NPZ')
    parser.add_argument('--kitti_root', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--gain_threshold', type=float, default=0.01)
    parser.add_argument('--severe_threshold', type=float, default=0.03)
    parser.add_argument('--grid_size', type=int, default=4)
    parser.add_argument('--max_frames', type=int, default=None)
    parser.add_argument('--validate_only', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.grid_size < 2:
        raise ValueError('--grid_size must be at least 2')
    if len(args.seed_bundle) != 2 or len(set(name for name, _ in args.seed_bundle)) != 2:
        raise ValueError('exactly two uniquely named --seed_bundle values are required')
    exports = [(name, path.resolve(), load_export(path.resolve()))
               for name, path in args.seed_bundle]
    point_dir = args.kitti_root.resolve() / 'training' / 'velodyne_depth'
    if args.validate_only:
        result = {
            'status': 'ready' if point_dir.is_dir() else 'missing_required_inputs',
            'point_directory': str(point_dir),
            'seed_bundles': [{'name': name, 'path': str(path),
                              'shape': list(export['valid'].shape)}
                             for name, path, export in exports],
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    from scipy.spatial import cKDTree
    rows, failures = [], []
    for seed_name, _, export in exports:
        frame_count = len(export['frame_id'])
        if args.max_frames is not None:
            frame_count = min(frame_count, args.max_frames)
        for frame_index in range(frame_count):
            frame_id = str(export['frame_id'][frame_index])
            selected = (export['valid'][frame_index]
                        & export['matched'][frame_index]
                        & np.isfinite(export['gain'][frame_index]))
            if not np.any(selected):
                continue
            point_path = point_dir / (frame_id + '.npy')
            if not point_path.is_file():
                failures.append({'seed_name': seed_name, 'frame_id': frame_id,
                                 'reason': 'missing point file'})
                continue
            try:
                points = np.load(point_path, allow_pickle=False).astype(np.float32, copy=False)
                source_masks(points)
                tree = cKDTree(points[:, :2])
                for proposal_index in np.flatnonzero(selected):
                    box = export['initial_rois'][frame_index, proposal_index]
                    radius = 0.6 * float(np.hypot(box[3], box[4]))
                    candidate = np.asarray(
                        tree.query_ball_point(box[:2], radius), dtype=np.int64)
                    features = coverage_features(
                        points[candidate], box, grid_size=args.grid_size)
                    gain = float(export['gain'][frame_index, proposal_index])
                    distance = float(export['distance'][frame_index, proposal_index])
                    rows.append({
                        'seed_name': seed_name,
                        'detector_seed': int(export['seed']),
                        'frame_id': frame_id,
                        'proposal_index': int(proposal_index),
                        'proposal_id': int(export['proposal_id'][frame_index, proposal_index]),
                        'gt_index': int(export['gt_index'][frame_index, proposal_index]),
                        'distance_m': distance,
                        'distance_slice': distance_slice(distance),
                        'xy_gain': gain,
                        'primary_group': group_name(gain, args.gain_threshold),
                        'severe_group': group_name(gain, args.severe_threshold),
                        **features,
                    })
            except Exception as error:
                failures.append({'seed_name': seed_name, 'frame_id': frame_id,
                                 'reason': str(error)})
    if not rows:
        raise RuntimeError('no proposal rows produced')

    seed_names, features, distances, quintiles, chains = analyze(
        rows, args.gain_threshold, args.severe_threshold)
    gates = build_gate(features, distances, seed_names)
    passed = [row['feature'] for row in gates
              if row['feature'] != 'vp_count' and row['passes_p02_gate']]
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / 'per_proposal.csv', rows)
    write_csv(output_dir / 'feature_summary.csv', features)
    write_csv(output_dir / 'distance_summary.csv', distances)
    write_csv(output_dir / 'quintiles.csv', quintiles)
    write_csv(output_dir / 'mechanism_chain.csv', chains)
    write_csv(output_dir / 'gate_summary.csv', gates)
    write_csv(output_dir / 'failed_frames.csv', failures)
    summary = {
        'status': 'complete' if not failures else 'partial',
        'experiment': 'VP-GP-P0.2',
        'seed_names': seed_names,
        'proposal_counts': {seed: sum(row['seed_name'] == seed for row in rows)
                            for seed in seed_names},
        'point_selection': 'VP inside 1.2x initial proposal',
        'grid': '%dx%d over the 1.2x canonical BEV region' % (
            args.grid_size, args.grid_size),
        'gain_threshold': args.gain_threshold,
        'severe_threshold': args.severe_threshold,
        'feature_names': list(FEATURE_NAMES),
        'failed_frame_count': len(failures),
        'passed_new_features': passed,
        'partial_coverage_supported': bool(passed),
        'gate_note': ('A project go/no-go heuristic. Passing requires both-seed '
                      'AUC/severe/far/monotonic criteria and improvement over vp_count.'),
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, gates, chains, output_dir / 'report.md')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
