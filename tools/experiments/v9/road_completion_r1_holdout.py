"""R1: evaluate frozen R0.5 on real 40-70 m road patches by leave-one-out.

No synthetic thinning is used.  For every eligible real distant patch, one
measured road point is hidden, all three frozen estimators predict its height,
and the process is repeated for every point in the patch.  The source surface
is propagated outward from two reliable near-road seed patches.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .road_completion_r0_core import (
    fit_height_plane, frame_paths, load_road_points, patch_bounds,
    patch_id_for_points, plane_heights, reliability_first_guided_fit)


METHODS = ('sparse_fit', 'neighbor', 'similarity_guided')
DISTANCE_BANDS = ((40.0, 50.0), (50.0, 60.0), (60.0, 70.0))


def band_label(bounds):
    return '%d-%dm' % (int(bounds[0]), int(bounds[1]))


def group_patch_points(road_points, region=(5.0, 70.0, -8.0, 8.0),
                       patch_size=(5.0, 2.0)):
    x_min, x_max, y_min, y_max = region
    ids, valid = patch_id_for_points(
        road_points, x_min, x_max, y_min, y_max, patch_size[0], patch_size[1])
    groups = {}
    for key_array in np.unique(ids[valid], axis=0):
        key = (int(key_array[0]), int(key_array[1]))
        mask = valid & (ids[:, 0] == key[0]) & (ids[:, 1] == key[1])
        groups[key] = np.asarray(road_points[mask], dtype=np.float64)
    return groups


def reliable_seed_models(groups, region=(5.0, 70.0, -8.0, 8.0),
                         patch_size=(5.0, 2.0), min_seed_points=20,
                         max_rmse=0.12, max_tilt_degrees=20.0):
    """Fit near seed patches with the exact reliability gate used by R0.5."""
    x_min, _, y_min, _ = region
    max_slope = math.tan(math.radians(max_tilt_degrees))
    models = {}
    for key, points in groups.items():
        model = fit_height_plane(points)
        if (model is None or len(points) < min_seed_points
                or model['rmse'] > max_rmse
                or np.linalg.norm(model['coefficients'][:2]) > max_slope):
            continue
        model['bounds'] = patch_bounds(
            key[0], key[1], x_min, y_min, patch_size[0], patch_size[1])
        models[key] = model
    return models


def build_propagated_chains(groups, region=(5.0, 70.0, -8.0, 8.0),
                            patch_size=(5.0, 2.0), min_seed_points=20,
                            max_rmse=0.12, max_tilt_degrees=20.0,
                            regularization=2.0):
    """Run frozen R0.5 outward from the first two consecutive reliable seeds."""
    seeds = reliable_seed_models(
        groups, region, patch_size, min_seed_points,
        max_rmse, max_tilt_degrees)
    x_min, x_max, y_min, y_max = region
    x_count = int(round((x_max - x_min) / patch_size[0]))
    y_count = int(round((y_max - y_min) / patch_size[1]))
    chains = {}
    for iy in range(y_count):
        start = next((ix for ix in range(x_count - 1)
                      if (ix, iy) in seeds and (ix + 1, iy) in seeds), None)
        if start is None:
            continue
        chain = {
            start: seeds[(start, iy)],
            start + 1: seeds[(start + 1, iy)],
        }
        for ix in range(start + 2, x_count):
            key = (ix, iy)
            bounds = patch_bounds(
                ix, iy, x_min, y_min, patch_size[0], patch_size[1])
            points = groups.get(key, np.empty((0, 3), dtype=np.float64))
            sparse = fit_height_plane(points)
            model, diagnostics = reliability_first_guided_fit(
                points, sparse, chain.get(ix - 1), chain.get(ix - 2),
                bounds, chain[ix - 1]['bounds'],
                regularization=regularization)
            if model is None:
                break
            model['bounds'] = bounds
            model['chain_guidance_source'] = diagnostics['guidance_source']
            chain[ix] = model
        chains[iy] = chain
    return chains


def target_band(bounds):
    center_x = (bounds[0] + bounds[1]) / 2.0
    return next((band_label(band) for band in DISTANCE_BANDS
                 if band[0] <= center_x < band[1]), None)


def evaluate_frame(frame_id, road_points, region=(5.0, 70.0, -8.0, 8.0),
                   patch_size=(5.0, 2.0), min_target_points=4,
                   min_seed_points=20, max_rmse=0.12,
                   max_tilt_degrees=20.0, regularization=2.0):
    """Return per-holdout rows and coverage counts for one frame."""
    groups = group_patch_points(road_points, region, patch_size)
    chains = build_propagated_chains(
        groups, region, patch_size, min_seed_points,
        max_rmse, max_tilt_degrees, regularization)
    x_min, _, y_min, _ = region
    rows = []
    coverage = defaultdict(lambda: {
        'observed_patch_count': 0, 'target_evaluable_count': 0,
        'source_chain_available_count': 0,
    })
    for key, points in sorted(groups.items()):
        bounds = patch_bounds(
            key[0], key[1], x_min, y_min, patch_size[0], patch_size[1])
        distance_band = target_band(bounds)
        if distance_band is None:
            continue
        stats = coverage[distance_band]
        stats['observed_patch_count'] += 1
        if len(points) < min_target_points:
            continue
        stats['target_evaluable_count'] += 1
        chain = chains.get(key[1], {})
        neighbor = chain.get(key[0] - 1)
        predecessor = chain.get(key[0] - 2)
        if neighbor is None or predecessor is None:
            continue
        stats['source_chain_available_count'] += 1
        for holdout_index in range(len(points)):
            input_mask = np.ones(len(points), dtype=bool)
            input_mask[holdout_index] = False
            input_points = points[input_mask]
            holdout = points[holdout_index]
            sparse = fit_height_plane(input_points)
            guided, diagnostics = reliability_first_guided_fit(
                input_points, sparse, neighbor, predecessor,
                bounds, neighbor['bounds'], regularization=regularization)
            estimates = {
                'sparse_fit': sparse,
                'neighbor': neighbor,
                'similarity_guided': guided,
            }
            for method in METHODS:
                model = estimates[method]
                valid = model is not None
                predicted_z = (float(plane_heights(
                    model['coefficients'], holdout[:2].reshape(1, 2))[0])
                               if valid else float('nan'))
                rows.append({
                    'frame_id': frame_id, 'patch_x': key[0], 'patch_y': key[1],
                    'density_band': distance_band,
                    'holdout_index': holdout_index, 'method': method,
                    'patch_point_count': len(points),
                    'input_point_count': len(input_points),
                    'holdout_x_m': holdout[0], 'holdout_y_m': holdout[1],
                    'holdout_z_m': holdout[2], 'predicted_z_m': predicted_z,
                    'absolute_error_m': (abs(predicted_z - holdout[2])
                                         if valid else float('nan')),
                    'valid': valid,
                    'safeguard_applied': diagnostics['safeguard_applied'],
                    'guidance_source': diagnostics['guidance_source'],
                    'similarity_weight': diagnostics['similarity_weight'],
                    'target_neighbor_angle_deg': diagnostics['angle_deg'],
                    'target_boundary_gap_m': diagnostics['boundary_gap_m'],
                    'source_continuity_weight': diagnostics['source_continuity_weight'],
                    'source_continuity_angle_deg': diagnostics['source_continuity_angle_deg'],
                    'source_boundary_gap_m': diagnostics['source_boundary_gap_m'],
                    'neighbor_chain_source': neighbor.get(
                        'chain_guidance_source', 'reliable_seed'),
                })
    return rows, dict(coverage)


def aggregate_patches(holdout_rows, failure_threshold=0.2,
                      catastrophic_threshold=1.0):
    groups = defaultdict(list)
    for row in holdout_rows:
        groups[(row['frame_id'], row['patch_x'], row['patch_y'],
                row['density_band'], row['method'])].append(row)
    patches = []
    for key, values in sorted(groups.items()):
        valid_errors = [row['absolute_error_m'] for row in values if row['valid']]
        all_valid = len(valid_errors) == len(values)
        mae = float(np.mean(valid_errors)) if valid_errors else float('nan')
        p90 = float(np.percentile(valid_errors, 90)) if valid_errors else float('nan')
        patches.append({
            'frame_id': key[0], 'patch_x': key[1], 'patch_y': key[2],
            'density_band': key[3], 'method': key[4],
            'patch_point_count': values[0]['patch_point_count'],
            'holdout_count': len(values), 'valid_holdout_count': len(valid_errors),
            'height_mae_m': mae, 'holdout_p90_m': p90,
            'failed': (not all_valid) or mae > failure_threshold,
            'catastrophic': (not all_valid) or mae > catastrophic_threshold,
            'valid': all_valid,
            'safeguard_fold_count': int(sum(
                row['safeguard_applied'] for row in values)),
        })
    return patches


def merge_coverage(frame_coverages):
    merged = defaultdict(lambda: {
        'observed_patch_count': 0, 'target_evaluable_count': 0,
        'source_chain_available_count': 0,
    })
    for coverage in frame_coverages:
        for band, values in coverage.items():
            for key, value in values.items():
                merged[band][key] += int(value)
    result = []
    for band in [band_label(value) for value in DISTANCE_BANDS]:
        values = merged[band]
        observed = values['observed_patch_count']
        evaluable = values['target_evaluable_count']
        available = values['source_chain_available_count']
        result.append(dict(values, density_band=band,
                           evaluable_rate=(float(evaluable) / observed
                                           if observed else 0.0),
                           source_chain_coverage=(float(available) / evaluable
                                                  if evaluable else 0.0)))
    return result


def summarize(patches, coverage, failure_threshold=0.2,
              catastrophic_threshold=1.0, min_improvement=0.20,
              max_guided_mae=0.15, min_frame_win_rate=0.60):
    groups = defaultdict(list)
    for row in patches:
        groups[(row['density_band'], row['method'])].append(row)
    aggregate = []
    for key in sorted(groups):
        values = groups[key]
        valid = [row for row in values if row['valid']]
        aggregate.append({
            'density_band': key[0], 'method': key[1],
            'patch_count': len(values),
            'height_mae_m': (float(np.mean([row['height_mae_m'] for row in valid]))
                             if valid else None),
            'height_p90_m': (float(np.percentile(
                [row['height_mae_m'] for row in valid], 90)) if valid else None),
            'failure_rate': float(np.mean([row['failed'] for row in values])),
            'catastrophic_rate': float(np.mean([
                row['catastrophic'] for row in values])),
            'catastrophic_count': int(sum(row['catastrophic'] for row in values)),
            'invalid_rate': float(np.mean([not row['valid'] for row in values])),
        })
    lookup = {(row['density_band'], row['method']): row for row in aggregate}
    checks = []
    for band in [band_label(value) for value in DISTANCE_BANDS]:
        sparse, guided = lookup.get((band, 'sparse_fit')), lookup.get((band, 'similarity_guided'))
        improvement = None
        if (sparse and guided and sparse['height_mae_m']
                and guided['height_mae_m'] is not None):
            improvement = 1.0 - guided['height_mae_m'] / sparse['height_mae_m']
        checks.append({
            'density_band': band, 'mae_improvement': improvement,
            'passes_improvement': improvement is not None and improvement >= min_improvement,
            'passes_absolute_mae': (guided is not None
                                    and guided['height_mae_m'] is not None
                                    and guided['height_mae_m'] <= max_guided_mae),
            'passes_p90': (sparse is not None and guided is not None
                           and guided['height_p90_m'] <= sparse['height_p90_m']),
            'passes_failure_rate': (sparse is not None and guided is not None
                                    and guided['failure_rate'] <= sparse['failure_rate']),
            'passes_catastrophic_rate': (sparse is not None and guided is not None
                                         and guided['catastrophic_rate']
                                         <= sparse['catastrophic_rate']),
            'passes_invalid_rate': (sparse is not None and guided is not None
                                    and guided['invalid_rate']
                                    <= sparse['invalid_rate']),
        })
    per_frame = defaultdict(lambda: defaultdict(list))
    for row in patches:
        if row['valid']:
            per_frame[row['frame_id']][row['method']].append(row['height_mae_m'])
    frame_wins = []
    for methods in per_frame.values():
        if methods['sparse_fit'] and methods['similarity_guided']:
            frame_wins.append(np.mean(methods['similarity_guided'])
                              < np.mean(methods['sparse_fit']))
    frame_win_rate = float(np.mean(frame_wins)) if frame_wins else 0.0
    go = (bool(checks)
          and all(check['passes_improvement'] and check['passes_absolute_mae']
                  and check['passes_p90'] and check['passes_failure_rate']
                  and check['passes_catastrophic_rate']
                  and check['passes_invalid_rate'] for check in checks)
          and frame_win_rate >= min_frame_win_rate)
    return {
        'status': 'complete' if patches else 'no_eligible_patches',
        'experiment': 'R1_real_distance_leave_one_out',
        'algorithm': 'frozen_R0.5_extreme_sparse_safeguard',
        'synthetic_thinning': False,
        'holdout_protocol': 'leave_one_point_out_within_each_target_patch',
        'failure_threshold_m': failure_threshold,
        'catastrophic_threshold_m': catastrophic_threshold,
        'aggregate': aggregate, 'coverage': coverage,
        'distance_band_checks': checks,
        'frame_count': len(set(row['frame_id'] for row in patches)),
        'frame_win_rate': frame_win_rate,
        'decision_on_evaluable_patches': 'GO' if go else 'NO_GO',
        'decision_rule': {
            'min_mae_improvement': min_improvement,
            'max_guided_mae_m': max_guided_mae,
            'min_frame_win_rate': min_frame_win_rate,
            'require_p90_not_worse': True,
            'require_failure_rate_not_worse': True,
            'require_catastrophic_rate_not_worse': True,
            'require_invalid_rate_not_worse': True,
        },
    }


def write_csv(path, rows):
    if not rows:
        return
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
    lines = ['# R1 real-distance holdout result', '',
             '| Distance | Method | Patch N | MAE | P90 | Failure | Catastrophic |',
             '|---|---|---:|---:|---:|---:|---:|']
    for row in summary['aggregate']:
        lines.append('| %s | %s | %d | %s | %s | %.2f%% | %.2f%% |' % (
            row['density_band'], row['method'], row['patch_count'],
            ('n/a' if row['height_mae_m'] is None else '%.4f m' % row['height_mae_m']),
            ('n/a' if row['height_p90_m'] is None else '%.4f m' % row['height_p90_m']),
            100 * row['failure_rate'], 100 * row['catastrophic_rate']))
    lines += ['', '## Coverage', '',
              '| Distance | Observed | N>=4 | Source chain | Evaluable rate | Source coverage |',
              '|---|---:|---:|---:|---:|---:|']
    for row in summary['coverage']:
        lines.append('| %s | %d | %d | %d | %.2f%% | %.2f%% |' % (
            row['density_band'], row['observed_patch_count'],
            row['target_evaluable_count'], row['source_chain_available_count'],
            100 * row['evaluable_rate'], 100 * row['source_chain_coverage']))
    lines += ['', '**Decision on evaluable patches: %s**' %
              summary['decision_on_evaluable_patches'], '',
              'Frame win rate: %.2f%%' % (100 * summary['frame_win_rate'])]
    (output_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kitti_root', type=Path, default=Path('E:/litianhong/kitti'))
    parser.add_argument('--velodyne_dir', type=Path)
    parser.add_argument('--ground_dir', type=Path)
    parser.add_argument('--split_file', type=Path)
    parser.add_argument('--output_dir', type=Path,
                        default=Path('output/v9/road_completion_r1_holdout/frame100'))
    parser.add_argument('--max_frames', type=int, default=100)
    parser.add_argument('--min_target_points', type=int, default=4)
    parser.add_argument('--min_seed_points', type=int, default=20)
    parser.add_argument('--regularization', type=float, default=2.0)
    parser.add_argument('--failure_threshold', type=float, default=0.20)
    parser.add_argument('--catastrophic_threshold', type=float, default=1.0)
    args = parser.parse_args()
    velodyne_dir = args.velodyne_dir or args.kitti_root / 'training' / 'velodyne'
    ground_dir = args.ground_dir or args.kitti_root / 'training' / 'ground_patchworkpp'
    paths = frame_paths(velodyne_dir, args.split_file, args.max_frames)
    if not paths:
        raise FileNotFoundError('no KITTI .bin files found in %s' % velodyne_dir)
    holdouts, frame_coverages, sources = [], [], defaultdict(int)
    for index, path in enumerate(paths, 1):
        road_points, source = load_road_points(
            path, ground_dir, (5.0, 70.0, -8.0, 8.0), (5.0, 2.0))
        sources[source] += 1
        frame_rows, coverage = evaluate_frame(
            path.stem, road_points,
            min_target_points=args.min_target_points,
            min_seed_points=args.min_seed_points,
            regularization=args.regularization)
        holdouts.extend(frame_rows)
        frame_coverages.append(coverage)
        print('[%d/%d] %s road_points=%d holdouts=%d source=%s' % (
            index, len(paths), path.stem, len(road_points), len(frame_rows), source))
    patches = aggregate_patches(
        holdouts, args.failure_threshold, args.catastrophic_threshold)
    summary = summarize(
        patches, merge_coverage(frame_coverages), args.failure_threshold,
        args.catastrophic_threshold)
    summary.update({
        'requested_frame_count': len(paths), 'ground_sources': dict(sources),
        'min_target_points': args.min_target_points,
        'min_seed_points': args.min_seed_points,
        'regularization': args.regularization,
        'frozen_from': 'R0.5',
    })
    write_outputs(args.output_dir, holdouts, patches, summary)
    print(json.dumps({
        'status': summary['status'],
        'decision_on_evaluable_patches': summary['decision_on_evaluable_patches'],
        'frame_count': summary['frame_count'], 'patch_rows': len(patches),
        'holdout_rows': len(holdouts),
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
