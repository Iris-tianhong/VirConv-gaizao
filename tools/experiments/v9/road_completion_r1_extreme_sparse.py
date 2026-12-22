"""R1-E: diagnose continuity on real distant patches with only 1-3 points.

Sparse Fit is intentionally absent because fewer than three input points
cannot identify a plane.  Leave-one-out evaluates three frozen road priors:
the recursive R0.5 chain, the nearest preceding qualified N>=4 local fit, and
the nearest preceding original R0.5-reliable N>=20 seed plane.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .road_completion_r0_core import (
    frame_paths, load_road_points, patch_bounds, plane_heights,
    reliability_first_guided_fit)
from .road_completion_r1_holdout import (
    DISTANCE_BANDS, band_label, build_propagated_chains, group_patch_points,
    reliable_seed_models, target_band)


METHODS = ('recursive_r05', 'nearest_n4_local', 'nearest_n20_seed')


def nearest_preceding_model(models, target_key):
    candidates = [(key[0], model) for key, model in models.items()
                  if key[1] == target_key[1] and key[0] < target_key[0]]
    if not candidates:
        return None, None
    source_x, model = max(candidates, key=lambda item: item[0])
    return model, int(target_key[0] - source_x)


def evaluate_frame(frame_id, road_points, region=(5.0, 70.0, -8.0, 8.0),
                   patch_size=(5.0, 2.0), max_target_points=3,
                   min_local_points=4, min_seed_points=20,
                   max_rmse=0.12, max_tilt_degrees=20.0,
                   regularization=2.0):
    groups = group_patch_points(road_points, region, patch_size)
    chains = build_propagated_chains(
        groups, region, patch_size, min_seed_points,
        max_rmse, max_tilt_degrees, regularization)
    local_models = reliable_seed_models(
        groups, region, patch_size, min_local_points,
        max_rmse, max_tilt_degrees)
    seed_models = reliable_seed_models(
        groups, region, patch_size, min_seed_points,
        max_rmse, max_tilt_degrees)
    x_min, _, y_min, _ = region
    rows = []
    coverage = defaultdict(lambda: defaultdict(lambda: {
        'target_patch_count': 0,
        'recursive_r05_available': 0,
        'nearest_n4_local_available': 0,
        'nearest_n20_seed_available': 0,
    }))
    for key, points in sorted(groups.items()):
        bounds = patch_bounds(
            key[0], key[1], x_min, y_min, patch_size[0], patch_size[1])
        distance_band = target_band(bounds)
        if distance_band is None or not 1 <= len(points) <= max_target_points:
            continue
        count_key = 'N=%d' % len(points)
        stats = coverage[distance_band][count_key]
        stats['target_patch_count'] += 1
        chain = chains.get(key[1], {})
        neighbor, predecessor = chain.get(key[0] - 1), chain.get(key[0] - 2)
        recursive_probe, _ = reliability_first_guided_fit(
            np.empty((0, 3), dtype=np.float64), None, neighbor, predecessor,
            bounds, neighbor['bounds'] if neighbor is not None else bounds,
            regularization=regularization)
        recursive_available = recursive_probe is not None
        nearest_local, local_gap = nearest_preceding_model(local_models, key)
        nearest_seed, seed_gap = nearest_preceding_model(seed_models, key)
        if recursive_available:
            stats['recursive_r05_available'] += 1
        if nearest_local is not None:
            stats['nearest_n4_local_available'] += 1
        if nearest_seed is not None:
            stats['nearest_n20_seed_available'] += 1
        for holdout_index in range(len(points)):
            input_mask = np.ones(len(points), dtype=bool)
            input_mask[holdout_index] = False
            input_points, holdout = points[input_mask], points[holdout_index]
            recursive, diagnostics = reliability_first_guided_fit(
                input_points, None, neighbor, predecessor,
                bounds, neighbor['bounds'] if neighbor is not None else bounds,
                regularization=regularization)
            estimates = {
                'recursive_r05': (recursive, 1 if recursive_available else None),
                'nearest_n4_local': (nearest_local, local_gap),
                'nearest_n20_seed': (nearest_seed, seed_gap),
            }
            for method in METHODS:
                model, source_gap = estimates[method]
                valid = model is not None
                predicted_z = (float(plane_heights(
                    model['coefficients'], holdout[:2].reshape(1, 2))[0])
                               if valid else float('nan'))
                rows.append({
                    'frame_id': frame_id, 'patch_x': key[0], 'patch_y': key[1],
                    'density_band': distance_band,
                    'target_point_count': len(points),
                    'input_point_count': len(input_points),
                    'holdout_index': holdout_index, 'method': method,
                    'source_gap_patches': (source_gap if source_gap is not None else -1),
                    'holdout_x_m': holdout[0], 'holdout_y_m': holdout[1],
                    'holdout_z_m': holdout[2], 'predicted_z_m': predicted_z,
                    'absolute_error_m': (abs(predicted_z - holdout[2])
                                         if valid else float('nan')),
                    'valid': valid,
                    'recursive_guidance_source': diagnostics['guidance_source'],
                    'source_continuity_weight': diagnostics['source_continuity_weight'],
                })
    return rows, coverage


def aggregate_patches(holdout_rows, failure_threshold=0.2,
                      catastrophic_threshold=1.0):
    groups = defaultdict(list)
    for row in holdout_rows:
        groups[(row['frame_id'], row['patch_x'], row['patch_y'],
                row['density_band'], row['target_point_count'],
                row['method'])].append(row)
    patches = []
    for key, values in sorted(groups.items()):
        valid_errors = [row['absolute_error_m'] for row in values if row['valid']]
        all_valid = len(valid_errors) == len(values)
        mae = float(np.mean(valid_errors)) if valid_errors else float('nan')
        patches.append({
            'frame_id': key[0], 'patch_x': key[1], 'patch_y': key[2],
            'density_band': key[3], 'target_point_count': key[4],
            'method': key[5], 'holdout_count': len(values),
            'valid_holdout_count': len(valid_errors),
            'height_mae_m': mae,
            'holdout_p90_m': (float(np.percentile(valid_errors, 90))
                              if valid_errors else float('nan')),
            'failed': all_valid and mae > failure_threshold,
            'catastrophic': all_valid and mae > catastrophic_threshold,
            'valid': all_valid,
            'source_gap_patches': values[0]['source_gap_patches'],
        })
    return patches


def merge_coverage(frame_coverages):
    merged = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for coverage in frame_coverages:
        for band, counts in coverage.items():
            for count_key, values in counts.items():
                for key, value in values.items():
                    merged[band][count_key][key] += int(value)
    rows = []
    for band in [band_label(value) for value in DISTANCE_BANDS]:
        for point_count in (1, 2, 3):
            count_key = 'N=%d' % point_count
            values = merged[band][count_key]
            target_count = values['target_patch_count']
            row = {'density_band': band, 'target_point_count': point_count,
                   'target_patch_count': target_count}
            for method in METHODS:
                available = values[method + '_available']
                row[method + '_available'] = available
                row[method + '_coverage'] = (float(available) / target_count
                                              if target_count else 0.0)
            rows.append(row)
    return rows


def summarize(patches, coverage, failure_threshold=0.2,
              catastrophic_threshold=1.0):
    detailed_groups, band_groups = defaultdict(list), defaultdict(list)
    for row in patches:
        detailed_groups[(row['density_band'], row['target_point_count'],
                         row['method'])].append(row)
        band_groups[(row['density_band'], row['method'])].append(row)

    def aggregate(groups, include_count):
        output = []
        for key in sorted(groups):
            values = groups[key]
            valid = [row for row in values if row['valid']]
            item = {
                'density_band': key[0], 'method': key[-1],
                'patch_count': len(values), 'valid_patch_count': len(valid),
                'coverage': float(len(valid)) / len(values) if values else 0.0,
                'height_mae_m': (float(np.mean([row['height_mae_m'] for row in valid]))
                                 if valid else None),
                'height_p90_m': (float(np.percentile(
                    [row['height_mae_m'] for row in valid], 90)) if valid else None),
                'failure_rate_on_valid': (float(np.mean([
                    row['failed'] for row in valid])) if valid else None),
                'catastrophic_rate_on_valid': (float(np.mean([
                    row['catastrophic'] for row in valid])) if valid else None),
                'catastrophic_count': int(sum(row['catastrophic'] for row in valid)),
                'mean_source_gap_patches': (float(np.mean([
                    row['source_gap_patches'] for row in valid])) if valid else None),
            }
            if include_count:
                item['target_point_count'] = key[1]
            output.append(item)
        return output

    return {
        'status': 'complete' if patches else 'no_extreme_sparse_patches',
        'experiment': 'R1-E_real_extreme_sparse_diagnostic',
        'target_point_counts': [1, 2, 3],
        'synthetic_thinning': False,
        'holdout_protocol': 'leave_one_point_out_no_sparse_fit',
        'diagnostic_only': True,
        'route_decision': 'MANUAL_REVIEW',
        'failure_threshold_m': failure_threshold,
        'catastrophic_threshold_m': catastrophic_threshold,
        'aggregate_by_distance': aggregate(band_groups, False),
        'aggregate_by_distance_and_point_count': aggregate(detailed_groups, True),
        'coverage': coverage,
        'frame_count': len(set(row['frame_id'] for row in patches)),
    }


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def write_outputs(output_dir, holdouts, patches, summary):
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / 'per_holdout.csv', holdouts)
    write_csv(output_dir / 'per_patch.csv', patches)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# R1-E real extreme-sparse diagnostic', '',
             '| Distance | Method | Valid/Total | MAE | P90 | Failure | Catastrophic | Source gap |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in summary['aggregate_by_distance']:
        lines.append('| %s | %s | %d/%d | %s | %s | %s | %s | %s |' % (
            row['density_band'], row['method'], row['valid_patch_count'],
            row['patch_count'],
            ('n/a' if row['height_mae_m'] is None else '%.4f m' % row['height_mae_m']),
            ('n/a' if row['height_p90_m'] is None else '%.4f m' % row['height_p90_m']),
            ('n/a' if row['failure_rate_on_valid'] is None
             else '%.2f%%' % (100 * row['failure_rate_on_valid'])),
            ('n/a' if row['catastrophic_rate_on_valid'] is None
             else '%.2f%%' % (100 * row['catastrophic_rate_on_valid'])),
            ('n/a' if row['mean_source_gap_patches'] is None
             else '%.2f' % row['mean_source_gap_patches'])))
    lines += ['', 'Diagnostic only: no automatic GO/NO_GO is emitted. Coverage must be read with error metrics.']
    (output_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kitti_root', type=Path, default=Path('E:/litianhong/kitti'))
    parser.add_argument('--velodyne_dir', type=Path)
    parser.add_argument('--ground_dir', type=Path)
    parser.add_argument('--split_file', type=Path)
    parser.add_argument('--output_dir', type=Path,
                        default=Path('output/v9/road_completion_r1_extreme/frame100'))
    parser.add_argument('--max_frames', type=int, default=100)
    parser.add_argument('--regularization', type=float, default=2.0)
    parser.add_argument('--failure_threshold', type=float, default=0.20)
    parser.add_argument('--catastrophic_threshold', type=float, default=1.0)
    args = parser.parse_args()
    velodyne_dir = args.velodyne_dir or args.kitti_root / 'training' / 'velodyne'
    ground_dir = args.ground_dir or args.kitti_root / 'training' / 'ground_patchworkpp'
    paths = frame_paths(velodyne_dir, args.split_file, args.max_frames)
    if not paths:
        raise FileNotFoundError('no KITTI .bin files found in %s' % velodyne_dir)
    holdouts, frame_coverages, ground_sources = [], [], defaultdict(int)
    for index, path in enumerate(paths, 1):
        road_points, source = load_road_points(
            path, ground_dir, (5.0, 70.0, -8.0, 8.0), (5.0, 2.0))
        ground_sources[source] += 1
        frame_rows, coverage = evaluate_frame(
            path.stem, road_points, regularization=args.regularization)
        holdouts.extend(frame_rows)
        frame_coverages.append(coverage)
        print('[%d/%d] %s road_points=%d holdouts=%d source=%s' % (
            index, len(paths), path.stem, len(road_points), len(frame_rows), source))
    patches = aggregate_patches(
        holdouts, args.failure_threshold, args.catastrophic_threshold)
    summary = summarize(
        patches, merge_coverage(frame_coverages),
        args.failure_threshold, args.catastrophic_threshold)
    summary.update({
        'requested_frame_count': len(paths),
        'ground_sources': dict(ground_sources),
        'regularization': args.regularization,
        'recursive_algorithm_frozen_from': 'R0.5',
        'local_baseline_min_points': 4,
        'seed_baseline_min_points': 20,
    })
    write_outputs(args.output_dir, holdouts, patches, summary)
    print(json.dumps({
        'status': summary['status'], 'frame_count': summary['frame_count'],
        'patch_rows': len(patches), 'holdout_rows': len(holdouts),
        'route_decision': summary['route_decision'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
