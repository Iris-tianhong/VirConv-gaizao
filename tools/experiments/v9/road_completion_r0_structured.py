"""Far-density-matched R0 using real distant road patches as templates.

Only thinning changes from the random control: point count and normalized BEV
layout come from real 40-50, 50-60, and 60-70 m road patches in the same frame.
The three estimators, lambda, thresholds, and GO rule remain fixed.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .road_completion_r0_core import (
    METHODS, build_patch_models, fit_height_plane, frame_paths,
    load_road_points, patch_bounds, patch_id_for_points, patch_metrics,
    reliability_first_guided_fit, similarity_guided_fit)


FAR_BANDS = ((40.0, 50.0), (50.0, 60.0), (60.0, 70.0))


def band_label(bounds):
    return '%d-%dm' % (int(bounds[0]), int(bounds[1]))


def far_density_templates(road_points, region=(5.0, 70.0, -8.0, 8.0),
                          patch_size=(5.0, 2.0), far_bands=FAR_BANDS,
                          min_template_points=3):
    """Group real far-patch normalized XY layouts by distance and y cell."""
    x_min, x_max, y_min, y_max = region
    ids, valid = patch_id_for_points(
        road_points, x_min, x_max, y_min, y_max, patch_size[0], patch_size[1])
    templates = defaultdict(lambda: defaultdict(list))
    for key_array in np.unique(ids[valid], axis=0):
        key = (int(key_array[0]), int(key_array[1]))
        bounds = patch_bounds(
            key[0], key[1], x_min, y_min, patch_size[0], patch_size[1])
        center_x = (bounds[0] + bounds[1]) / 2.0
        matching_band = next((band for band in far_bands
                              if band[0] <= center_x < band[1]), None)
        if matching_band is None:
            continue
        mask = valid & (ids[:, 0] == key[0]) & (ids[:, 1] == key[1])
        local = np.asarray(road_points[mask], dtype=np.float64)
        if len(local) < min_template_points:
            continue
        normalized = np.column_stack((
            (local[:, 0] - bounds[0]) / patch_size[0],
            (local[:, 1] - bounds[2]) / patch_size[1],
        ))
        templates[band_label(matching_band)][key[1]].append(normalized)
    return templates


def match_template_to_target(target_points, target_bounds, normalized_xy, rng,
                             min_sparse_points=3):
    """Select unique target points nearest to a real far-patch BEV pattern."""
    target = np.asarray(target_points, dtype=np.float64)
    layout = np.asarray(normalized_xy, dtype=np.float64)
    desired = min(len(layout), len(target))
    if desired < min_sparse_points:
        return None
    layout = (layout[rng.choice(len(layout), desired, replace=False)]
              if len(layout) > desired else layout[rng.permutation(len(layout))])
    x0, x1, y0, y1 = target_bounds
    mapped = np.column_stack((
        x0 + layout[:, 0] * (x1 - x0),
        y0 + layout[:, 1] * (y1 - y0),
    ))
    available = np.ones(len(target), dtype=bool)
    selected = []
    for xy in mapped:
        candidates = np.flatnonzero(available)
        if not len(candidates):
            break
        distance_sq = np.sum((target[candidates, :2] - xy) ** 2, axis=1)
        chosen = int(candidates[np.argmin(distance_sq)])
        selected.append(chosen)
        available[chosen] = False
    return target[np.asarray(selected, dtype=np.int64)]


def evaluate_frame_structured(frame_id, road_points, repeats, rng,
                              region=(5.0, 70.0, -8.0, 8.0),
                              patch_size=(5.0, 2.0),
                              target_range=(25.0, 40.0),
                              min_full_points=20, max_rmse=0.12,
                              max_tilt_degrees=20.0,
                              failure_threshold=0.2, regularization=2.0,
                              extreme_sparse_safeguard=False):
    models = build_patch_models(
        road_points, region, patch_size, min_full_points,
        max_rmse, max_tilt_degrees)
    templates = far_density_templates(road_points, region, patch_size)
    rows = []
    for key, truth in sorted(models.items()):
        center_x = (truth['bounds'][0] + truth['bounds'][1]) / 2.0
        if not target_range[0] <= center_x < target_range[1]:
            continue
        neighbor = models.get((key[0] - 1, key[1]))
        if neighbor is None:
            continue
        predecessor = models.get((key[0] - 2, key[1]))
        for density_band in sorted(templates):
            candidates = templates[density_band].get(key[1], [])
            if not candidates:
                continue
            for repeat in range(repeats):
                layout = candidates[int(rng.randint(len(candidates)))]
                sparse_points = match_template_to_target(
                    truth['points'], truth['bounds'], layout, rng)
                if sparse_points is None:
                    continue
                sparse = fit_height_plane(sparse_points)
                if extreme_sparse_safeguard:
                    guided, diagnostics = reliability_first_guided_fit(
                        sparse_points, sparse, neighbor, predecessor,
                        truth['bounds'], neighbor['bounds'],
                        regularization=regularization)
                else:
                    guided, diagnostics = similarity_guided_fit(
                        sparse_points, sparse, neighbor, truth['bounds'],
                        regularization=regularization)
                    diagnostics.update({
                        'safeguard_applied': False,
                        'guidance_source': 'target_similarity',
                        'source_continuity_weight': float('nan'),
                        'source_continuity_angle_deg': float('nan'),
                        'source_boundary_gap_m': float('nan'),
                    })
                estimates = {
                    'sparse_fit': None if sparse is None else sparse['coefficients'],
                    'neighbor': neighbor['coefficients'],
                    'similarity_guided': (None if guided is None
                                          else guided['coefficients']),
                }
                for method in METHODS:
                    metrics = patch_metrics(
                        estimates[method], truth['coefficients'], truth['bounds'],
                        failure_threshold=failure_threshold)
                    rows.append({
                        'frame_id': frame_id, 'patch_x': key[0], 'patch_y': key[1],
                        'center_x_m': center_x, 'density_band': density_band,
                        'repeat': repeat, 'method': method,
                        'full_point_count': len(truth['points']),
                        'sparse_point_count': len(sparse_points),
                        'effective_retention': float(len(sparse_points)) / len(truth['points']),
                        'template_point_count': len(layout),
                        'truth_rmse_m': truth['rmse'],
                        'neighbor_rmse_m': neighbor['rmse'],
                        'similarity_weight': diagnostics['similarity_weight'],
                        'neighbor_angle_deg': diagnostics['angle_deg'],
                        'boundary_gap_m': diagnostics['boundary_gap_m'],
                        'safeguard_enabled': bool(extreme_sparse_safeguard),
                        'safeguard_applied': diagnostics['safeguard_applied'],
                        'guidance_source': diagnostics['guidance_source'],
                        'source_continuity_weight': diagnostics['source_continuity_weight'],
                        'source_continuity_angle_deg': diagnostics['source_continuity_angle_deg'],
                        'source_boundary_gap_m': diagnostics['source_boundary_gap_m'],
                        'height_mae_m': metrics['height_mae_m'],
                        'angle_error_deg': metrics['angle_error_deg'],
                        'failed': metrics['failed'], 'valid': metrics['valid'],
                    })
    return rows


def summarize_structured(rows, failure_threshold=0.2, min_improvement=0.20,
                         max_guided_mae=0.15, min_frame_win_rate=0.60):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['density_band'], row['method'])].append(row)
    aggregate = []
    for key in sorted(groups):
        values = groups[key]
        valid = [row for row in values if row['valid']]
        aggregate.append({
            'density_band': key[0], 'method': key[1], 'sample_count': len(values),
            'mean_sparse_point_count': float(np.mean(
                [row['sparse_point_count'] for row in values])),
            'mean_effective_retention': float(np.mean(
                [row['effective_retention'] for row in values])),
            'height_mae_m': (float(np.mean([row['height_mae_m'] for row in valid]))
                             if valid else None),
            'height_p90_m': (float(np.percentile(
                [row['height_mae_m'] for row in valid], 90)) if valid else None),
            'angle_error_deg': (float(np.mean([row['angle_error_deg'] for row in valid]))
                                if valid else None),
            'failure_rate': float(np.mean([row['failed'] for row in values])),
            'invalid_rate': float(np.mean([not row['valid'] for row in values])),
            'catastrophic_gt_1m_count': int(sum(
                row['valid'] and row['height_mae_m'] > 1.0 for row in values)),
            'catastrophic_gt_1m_rate': float(np.mean([
                row['valid'] and row['height_mae_m'] > 1.0 for row in values])),
        })
    lookup = {(row['density_band'], row['method']): row for row in aggregate}
    checks = []
    for density_band in sorted(set(row['density_band'] for row in rows)):
        sparse = lookup.get((density_band, 'sparse_fit'))
        neighbor = lookup.get((density_band, 'neighbor'))
        guided = lookup.get((density_band, 'similarity_guided'))
        improvement = None
        if (sparse and guided and sparse['height_mae_m']
                and guided['height_mae_m'] is not None):
            improvement = 1.0 - guided['height_mae_m'] / sparse['height_mae_m']
        checks.append({
            'density_band': density_band, 'mae_improvement': improvement,
            'passes_improvement': improvement is not None and improvement >= min_improvement,
            'passes_absolute_mae': (guided is not None
                                    and guided['height_mae_m'] is not None
                                    and guided['height_mae_m'] <= max_guided_mae),
            'passes_p90': (sparse is not None and guided is not None
                           and sparse['height_p90_m'] is not None
                           and guided['height_p90_m'] is not None
                           and guided['height_p90_m'] <= sparse['height_p90_m']),
            'passes_failure_rate': (sparse is not None and guided is not None
                                    and guided['failure_rate'] <= sparse['failure_rate']),
            'beats_neighbor': (neighbor is not None and guided is not None
                               and neighbor['height_mae_m'] is not None
                               and guided['height_mae_m'] is not None
                               and guided['height_mae_m'] <= neighbor['height_mae_m']),
        })
    paired = defaultdict(dict)
    for row in rows:
        if row['valid']:
            key = (row['frame_id'], row['density_band'], row['patch_x'],
                   row['patch_y'], row['repeat'])
            paired[row['frame_id']][(key, row['method'])] = row['height_mae_m']
    frame_results = []
    for values in paired.values():
        keys = set(key for key, method in values if method == 'sparse_fit')
        wins = [values[(key, 'similarity_guided')] < values[(key, 'sparse_fit')]
                for key in keys if (key, 'similarity_guided') in values]
        if wins:
            frame_results.append(float(np.mean(wins)) > 0.5)
    frame_win_rate = float(np.mean(frame_results)) if frame_results else 0.0
    go = (bool(checks)
          and all(check['passes_improvement'] and check['passes_absolute_mae']
                  and check['passes_p90'] and check['passes_failure_rate']
                  for check in checks)
          and frame_win_rate >= min_frame_win_rate)
    safeguard_enabled = any(row.get('safeguard_enabled', False) for row in rows)
    return {
        'status': 'complete' if rows else 'no_eligible_patches',
        'thinning_mode': 'far_density_matched_structured',
        'experiment': ('R0.5_extreme_sparse_safeguard'
                       if safeguard_enabled else 'R0_structured'),
        'extreme_sparse_safeguard': safeguard_enabled,
        'far_density_bands_m': [list(band) for band in FAR_BANDS],
        'failure_threshold_m': failure_threshold,
        'aggregate': aggregate, 'density_band_checks': checks,
        'frame_count': len(set(row['frame_id'] for row in rows)),
        'frame_win_rate': frame_win_rate,
        'decision': 'GO' if go else 'NO_GO',
        'decision_rule': {
            'min_mae_improvement': min_improvement,
            'max_guided_mae_m': max_guided_mae,
            'min_frame_win_rate': min_frame_win_rate,
            'require_p90_not_worse': True,
            'require_failure_rate_not_worse': True,
            'require_beats_neighbor': False,
        },
    }


def load_trial_rows(path):
    """Load an existing structured per-trial CSV for reproducible re-summary."""
    integer_keys = {
        'patch_x', 'patch_y', 'repeat', 'full_point_count',
        'sparse_point_count', 'template_point_count',
    }
    boolean_keys = {'failed', 'valid', 'safeguard_enabled', 'safeguard_applied'}
    string_keys = {'frame_id', 'density_band', 'method', 'guidance_source'}
    rows = []
    with path.open('r', newline='', encoding='utf-8') as stream:
        for raw in csv.DictReader(stream):
            row = {}
            for key, value in raw.items():
                if key in string_keys:
                    row[key] = value
                elif key in integer_keys:
                    row[key] = int(value)
                elif key in boolean_keys:
                    row[key] = value.lower() == 'true'
                else:
                    row[key] = float(value)
            rows.append(row)
    return rows


def write_outputs(output_dir, rows, summary, write_trials=True):
    output_dir.mkdir(parents=True, exist_ok=True)
    if rows and write_trials:
        with (output_dir / 'per_trial.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# R0 far-density-matched result', '',
             '| Far template | Method | Mean N | Effective retention | Height MAE | P90 | Angle | Failure | >1m | N |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in summary['aggregate']:
        lines.append('| %s | %s | %.2f | %.2f%% | %s | %s | %s | %.2f%% | %d | %d |' % (
            row['density_band'], row['method'], row['mean_sparse_point_count'],
            100 * row['mean_effective_retention'],
            ('n/a' if row['height_mae_m'] is None else '%.4f m' % row['height_mae_m']),
            ('n/a' if row['height_p90_m'] is None else '%.4f m' % row['height_p90_m']),
            ('n/a' if row['angle_error_deg'] is None else '%.3f deg' % row['angle_error_deg']),
            100 * row['failure_rate'], row['catastrophic_gt_1m_count'],
            row['sample_count']))
    lines += ['', '**Decision: %s**' % summary['decision'], '',
              'Thinning: `far_density_matched_structured`',
              'Frame win rate: %.2f%%' % (100 * summary['frame_win_rate'])]
    (output_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kitti_root', type=Path, default=Path('E:/litianhong/kitti'))
    parser.add_argument('--velodyne_dir', type=Path)
    parser.add_argument('--ground_dir', type=Path)
    parser.add_argument('--split_file', type=Path)
    parser.add_argument('--output_dir', type=Path)
    parser.add_argument('--max_frames', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20260927)
    parser.add_argument('--min_full_points', type=int, default=20)
    parser.add_argument('--regularization', type=float, default=2.0)
    parser.add_argument('--failure_threshold', type=float, default=0.20)
    parser.add_argument('--summary_only_csv', type=Path,
                        help='recompute summary/report from an existing per_trial.csv')
    parser.add_argument('--extreme_sparse_safeguard', action='store_true',
                        help='R0.5: use reliable source continuity when N<=3')
    args = parser.parse_args()
    if args.output_dir is None:
        if args.summary_only_csv:
            args.output_dir = args.summary_only_csv.parent / 'recomputed'
        else:
            args.output_dir = Path(
                'output/v9/road_completion_r05_structured/frame100'
                if args.extreme_sparse_safeguard
                else 'output/v9/road_completion_r0_structured/frame100')
    if args.summary_only_csv:
        rows = load_trial_rows(args.summary_only_csv)
        summary = summarize_structured(
            rows, failure_threshold=args.failure_threshold)
        summary['source_per_trial_csv'] = str(args.summary_only_csv.resolve())
        summary['summary_recomputed_without_pointcloud_rerun'] = True
        write_outputs(args.output_dir, rows, summary, write_trials=False)
        print(json.dumps({'status': summary['status'],
                          'decision': summary['decision'],
                          'frame_count': summary['frame_count'],
                          'trial_count': len(rows)}, ensure_ascii=False))
        return
    velodyne_dir = args.velodyne_dir or args.kitti_root / 'training' / 'velodyne'
    ground_dir = args.ground_dir or args.kitti_root / 'training' / 'ground_patchworkpp'
    paths = frame_paths(velodyne_dir, args.split_file, args.max_frames)
    if not paths:
        raise FileNotFoundError('no KITTI .bin files found in %s' % velodyne_dir)
    rng, rows, sources = np.random.RandomState(args.seed), [], defaultdict(int)
    for index, path in enumerate(paths, 1):
        road_points, source = load_road_points(
            path, ground_dir, (5.0, 70.0, -8.0, 8.0), (5.0, 2.0))
        sources[source] += 1
        frame_rows = evaluate_frame_structured(
            path.stem, road_points, args.repeats, rng,
            min_full_points=args.min_full_points,
            failure_threshold=args.failure_threshold,
            regularization=args.regularization,
            extreme_sparse_safeguard=args.extreme_sparse_safeguard)
        rows.extend(frame_rows)
        print('[%d/%d] %s road_points=%d trials=%d source=%s' % (
            index, len(paths), path.stem, len(road_points), len(frame_rows), source))
    summary = summarize_structured(rows, failure_threshold=args.failure_threshold)
    summary.update({'requested_frame_count': len(paths),
                    'ground_sources': dict(sources), 'seed': args.seed,
                    'repeats': args.repeats,
                    'estimators_changed_from_random_r0': bool(
                        args.extreme_sparse_safeguard),
                    'fixed_change': ('N<=3 target veto replaced by two-source continuity'
                                     if args.extreme_sparse_safeguard else None)})
    write_outputs(args.output_dir, rows, summary)
    print(json.dumps({'status': summary['status'], 'decision': summary['decision'],
                      'frame_count': summary['frame_count'],
                      'trial_count': len(rows)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
