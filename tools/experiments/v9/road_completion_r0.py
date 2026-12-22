"""R0: test whether local road continuity improves sparse patch planes.

This is a NumPy-only, read-only KITTI experiment.  A well-supported mid-range
road patch is fitted from all available road points as pseudo ground truth,
then repeatedly downsampled.  Three estimators are compared:

  A: sparse target points only;
  B: the nearest reliable patch closer to the sensor;
  C: sparse target points regularized toward B when their geometry agrees.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


METHODS = ('sparse_fit', 'neighbor', 'similarity_guided')


def fit_height_plane(points_xyz):
    """Fit z=ax+by+c and return a small diagnostic dictionary."""
    points = np.asarray(points_xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3 or len(points) < 3:
        return None
    design = np.column_stack((points[:, 0], points[:, 1], np.ones(len(points))))
    if np.linalg.matrix_rank(design) < 3:
        return None
    try:
        coefficients = np.linalg.lstsq(design, points[:, 2], rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(coefficients).all():
        return None
    residual = points[:, 2] - design.dot(coefficients)
    return {
        'coefficients': coefficients,
        'rmse': float(np.sqrt(np.mean(residual ** 2))),
        'count': int(len(points)),
    }


def plane_normal(coefficients):
    normal = np.asarray([-coefficients[0], -coefficients[1], 1.0])
    return normal / np.linalg.norm(normal)


def angle_error_degrees(first, second):
    cosine = float(np.clip(np.dot(plane_normal(first), plane_normal(second)),
                           -1.0, 1.0))
    if cosine >= 1.0 - 1e-12:
        return 0.0
    return float(np.degrees(np.arccos(cosine)))


def plane_heights(coefficients, xy):
    xy = np.asarray(xy, dtype=np.float64)
    return coefficients[0] * xy[:, 0] + coefficients[1] * xy[:, 1] + coefficients[2]


def evaluation_grid(bounds, steps_x=6, steps_y=5):
    x0, x1, y0, y1 = bounds
    xs, ys = np.meshgrid(np.linspace(x0, x1, steps_x),
                         np.linspace(y0, y1, steps_y))
    return np.column_stack((xs.ravel(), ys.ravel()))


def patch_metrics(predicted, truth, bounds, failure_threshold=0.2):
    if predicted is None:
        return {'height_mae_m': float('nan'), 'angle_error_deg': float('nan'),
                'failed': True, 'valid': False}
    grid = evaluation_grid(bounds)
    mae = float(np.mean(np.abs(
        plane_heights(predicted, grid) - plane_heights(truth, grid))))
    angle = angle_error_degrees(predicted, truth)
    return {'height_mae_m': mae, 'angle_error_deg': angle,
            'failed': bool(mae > failure_threshold), 'valid': True}


def similarity_weight(sparse_model, neighbor_model, bounds,
                      angle_scale_deg=5.0, height_scale_m=0.20,
                      rmse_scale_m=0.10, max_angle_deg=15.0,
                      max_boundary_gap_m=0.50):
    """Causal agreement score using only sparse target and neighbor models."""
    if sparse_model is None or neighbor_model is None:
        return 0.0, {'angle_deg': float('nan'), 'boundary_gap_m': float('nan')}
    target = sparse_model['coefficients']
    neighbor = neighbor_model['coefficients']
    angle = angle_error_degrees(target, neighbor)
    x0, _, y0, y1 = bounds
    boundary_xy = np.asarray([[x0, y0], [x0, (y0 + y1) / 2.0], [x0, y1]])
    gap = float(np.mean(np.abs(
        plane_heights(target, boundary_xy) - plane_heights(neighbor, boundary_xy))))
    diagnostics = {'angle_deg': angle, 'boundary_gap_m': gap}
    if angle > max_angle_deg or gap > max_boundary_gap_m:
        return 0.0, diagnostics
    rmse = float(sparse_model['rmse']) + float(neighbor_model['rmse'])
    weight = math.exp(-angle / angle_scale_deg - gap / height_scale_m
                      - rmse / rmse_scale_m)
    return float(weight), diagnostics


def similarity_guided_fit(sparse_points, sparse_model, neighbor_model, bounds,
                          regularization=2.0, **similarity_options):
    """Fit C as normalized data loss plus a continuity prior on the patch grid."""
    weight, diagnostics = similarity_weight(
        sparse_model, neighbor_model, bounds, **similarity_options)
    diagnostics['similarity_weight'] = weight
    if sparse_model is None:
        return None, diagnostics
    if neighbor_model is None or weight <= 0.0 or regularization <= 0.0:
        return sparse_model, diagnostics
    points = np.asarray(sparse_points, dtype=np.float64)
    data_design = np.column_stack((points[:, 0], points[:, 1], np.ones(len(points))))
    anchors = evaluation_grid(bounds, steps_x=3, steps_y=3)
    prior_design = np.column_stack((anchors, np.ones(len(anchors))))
    prior_z = plane_heights(neighbor_model['coefficients'], anchors)
    # Normalization makes lambda independent of sparse point count.
    data_scale = 1.0 / math.sqrt(len(points))
    prior_scale = math.sqrt(regularization * weight / len(anchors))
    design = np.vstack((data_design * data_scale, prior_design * prior_scale))
    target = np.r_[points[:, 2] * data_scale, prior_z * prior_scale]
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    residual = points[:, 2] - plane_heights(coefficients, points[:, :2])
    return {
        'coefficients': coefficients,
        'rmse': float(np.sqrt(np.mean(residual ** 2))),
        'count': int(len(points)),
    }, diagnostics


def patch_bounds(ix, iy, x_min, y_min, patch_x, patch_y):
    x0, y0 = x_min + ix * patch_x, y_min + iy * patch_y
    return (x0, x0 + patch_x, y0, y0 + patch_y)


def patch_id_for_points(points_xyz, x_min, x_max, y_min, y_max,
                        patch_x, patch_y):
    xyz = np.asarray(points_xyz)
    valid = ((xyz[:, 0] >= x_min) & (xyz[:, 0] < x_max)
             & (xyz[:, 1] >= y_min) & (xyz[:, 1] < y_max))
    ids = np.full((len(xyz), 2), -1, dtype=np.int64)
    ids[valid, 0] = np.floor((xyz[valid, 0] - x_min) / patch_x).astype(np.int64)
    ids[valid, 1] = np.floor((xyz[valid, 1] - y_min) / patch_y).astype(np.int64)
    return ids, valid


def geometric_ground_candidates(points_xyz, patch_ids, valid,
                                low_quantile=25.0, height_band=0.30):
    """Fallback ground extraction: retain each patch's low, compact z band."""
    points = np.asarray(points_xyz, dtype=np.float64)
    keep = np.zeros(len(points), dtype=bool)
    for key in np.unique(patch_ids[valid], axis=0):
        mask = valid & (patch_ids[:, 0] == key[0]) & (patch_ids[:, 1] == key[1])
        local = points[mask]
        if not len(local):
            continue
        cutoff = np.percentile(local[:, 2], low_quantile) + height_band
        keep[mask] = local[:, 2] <= cutoff
    return keep


def load_road_points(bin_path, ground_dir, region, patch_size):
    raw = np.fromfile(str(bin_path), dtype=np.float32)
    if raw.size % 4:
        raise ValueError('invalid KITTI point cloud: %s' % bin_path)
    points = raw.reshape(-1, 4)
    x_min, x_max, y_min, y_max = region
    ids, valid = patch_id_for_points(
        points[:, :3], x_min, x_max, y_min, y_max,
        patch_size[0], patch_size[1])
    mask_path = ground_dir / (bin_path.stem + '.npz') if ground_dir else None
    if mask_path is not None and mask_path.is_file():
        with np.load(str(mask_path)) as payload:
            ground_mask = np.asarray(payload['ground_mask'], dtype=bool)
        if len(ground_mask) != len(points):
            raise ValueError('ground mask length mismatch: %s' % mask_path)
        source = 'ground_mask'
    else:
        ground_mask = geometric_ground_candidates(points[:, :3], ids, valid)
        source = 'geometric_fallback'
    return points[valid & ground_mask, :3].astype(np.float64), source


def build_patch_models(road_points, region, patch_size, min_points,
                       max_rmse, max_tilt_degrees):
    x_min, x_max, y_min, y_max = region
    ids, valid = patch_id_for_points(
        road_points, x_min, x_max, y_min, y_max, patch_size[0], patch_size[1])
    models = {}
    max_slope = math.tan(math.radians(max_tilt_degrees))
    for key in np.unique(ids[valid], axis=0):
        key = (int(key[0]), int(key[1]))
        mask = valid & (ids[:, 0] == key[0]) & (ids[:, 1] == key[1])
        local = road_points[mask]
        model = fit_height_plane(local)
        if (model is None or len(local) < min_points or model['rmse'] > max_rmse
                or np.linalg.norm(model['coefficients'][:2]) > max_slope):
            continue
        model['points'] = local
        model['bounds'] = patch_bounds(
            key[0], key[1], x_min, y_min, patch_size[0], patch_size[1])
        models[key] = model
    return models


def evaluate_frame(frame_id, road_points, retention_rates, repeats, rng,
                   region=(5.0, 70.0, -8.0, 8.0), patch_size=(5.0, 2.0),
                   target_range=(25.0, 40.0), min_full_points=20,
                   min_sparse_points=3, max_rmse=0.12,
                   max_tilt_degrees=20.0, failure_threshold=0.2,
                   regularization=2.0):
    models = build_patch_models(
        road_points, region, patch_size, min_full_points,
        max_rmse, max_tilt_degrees)
    rows = []
    for key, truth in sorted(models.items()):
        center_x = (truth['bounds'][0] + truth['bounds'][1]) / 2.0
        if center_x < target_range[0] or center_x >= target_range[1]:
            continue
        neighbor_key = (key[0] - 1, key[1])
        neighbor = models.get(neighbor_key)
        if neighbor is None:
            continue
        for retention in retention_rates:
            sample_count = max(min_sparse_points,
                               int(round(len(truth['points']) * retention)))
            sample_count = min(sample_count, len(truth['points']))
            for repeat in range(repeats):
                choice = rng.choice(len(truth['points']), sample_count, replace=False)
                sparse_points = truth['points'][choice]
                sparse = fit_height_plane(sparse_points)
                guided, diagnostics = similarity_guided_fit(
                    sparse_points, sparse, neighbor, truth['bounds'],
                    regularization=regularization)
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
                        'center_x_m': center_x, 'retention': retention,
                        'repeat': repeat, 'method': method,
                        'full_point_count': len(truth['points']),
                        'sparse_point_count': sample_count,
                        'truth_rmse_m': truth['rmse'],
                        'neighbor_rmse_m': neighbor['rmse'],
                        'similarity_weight': diagnostics['similarity_weight'],
                        'neighbor_angle_deg': diagnostics['angle_deg'],
                        'boundary_gap_m': diagnostics['boundary_gap_m'],
                        'height_mae_m': metrics['height_mae_m'],
                        'angle_error_deg': metrics['angle_error_deg'],
                        'failed': metrics['failed'], 'valid': metrics['valid'],
                    })
    return rows


def summarize(rows, failure_threshold=0.2, min_improvement=0.20,
              max_guided_mae=0.15, min_frame_win_rate=0.60):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['retention'], row['method'])].append(row)
    table = []
    for key in sorted(groups):
        values = groups[key]
        valid_mae = [r['height_mae_m'] for r in values if r['valid']]
        valid_angle = [r['angle_error_deg'] for r in values if r['valid']]
        table.append({
            'retention': key[0], 'method': key[1], 'sample_count': len(values),
            'height_mae_m': (float(np.mean(valid_mae)) if valid_mae else None),
            'angle_error_deg': (float(np.mean(valid_angle)) if valid_angle else None),
            'failure_rate': float(np.mean([r['failed'] for r in values])),
            'invalid_rate': float(np.mean([not r['valid'] for r in values])),
        })
    lookup = {(r['retention'], r['method']): r for r in table}
    retention_checks = []
    for retention in sorted(set(r['retention'] for r in rows)):
        sparse = lookup.get((retention, 'sparse_fit'))
        guided = lookup.get((retention, 'similarity_guided'))
        if not sparse or not guided or not sparse['height_mae_m'] or guided['height_mae_m'] is None:
            improvement = None
        else:
            improvement = 1.0 - guided['height_mae_m'] / sparse['height_mae_m']
        neighbor = lookup.get((retention, 'neighbor'))
        beats_neighbor = (neighbor is not None
                          and neighbor['height_mae_m'] is not None
                          and guided is not None
                          and guided['height_mae_m'] is not None
                          and guided['height_mae_m'] <= neighbor['height_mae_m'])
        retention_checks.append({
            'retention': retention, 'mae_improvement': improvement,
            'passes_improvement': improvement is not None and improvement >= min_improvement,
            'passes_absolute_mae': (guided is not None
                                    and guided['height_mae_m'] is not None
                                    and guided['height_mae_m'] <= max_guided_mae),
            'beats_neighbor': beats_neighbor,
        })
    by_frame = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row['valid']:
            key = (row['frame_id'], row['retention'], row['patch_x'],
                   row['patch_y'], row['repeat'])
            by_frame[row['frame_id']][row['method']].append((key, row['height_mae_m']))
    frame_wins = []
    for frame_id, methods in by_frame.items():
        sparse = dict(methods['sparse_fit'])
        guided = dict(methods['similarity_guided'])
        shared = sorted(set(sparse) & set(guided))
        if shared:
            frame_wins.append(float(np.mean([guided[k] < sparse[k] for k in shared])))
    frame_win_rate = float(np.mean([value > 0.5 for value in frame_wins])) if frame_wins else 0.0
    go = (bool(retention_checks)
          and all(c['passes_improvement'] and c['passes_absolute_mae']
                  and c['beats_neighbor']
                  for c in retention_checks)
          and frame_win_rate >= min_frame_win_rate)
    return {
        'status': 'complete' if rows else 'no_eligible_patches',
        'failure_threshold_m': failure_threshold,
        'aggregate': table, 'retention_checks': retention_checks,
        'frame_count': len(set(r['frame_id'] for r in rows)),
        'frame_win_rate': frame_win_rate,
        'decision': 'GO' if go else 'NO_GO',
        'decision_rule': {
            'min_mae_improvement': min_improvement,
            'max_guided_mae_m': max_guided_mae,
            'min_frame_win_rate': min_frame_win_rate,
        },
    }


def write_outputs(output_dir, rows, summary):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / 'per_trial.csv'
    if rows:
        with csv_path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = [
        '# R0 road completion result', '',
        '| Retained | Method | Height MAE | Angle error | Failure rate | Invalid rate | N |',
        '|---:|---|---:|---:|---:|---:|---:|',
    ]
    for row in summary['aggregate']:
        mae = 'n/a' if row['height_mae_m'] is None else '%.4f m' % row['height_mae_m']
        angle = ('n/a' if row['angle_error_deg'] is None
                 else '%.3f deg' % row['angle_error_deg'])
        lines.append('| %d%% | %s | %s | %s | %.2f%% | %.2f%% | %d |' % (
            int(round(100 * row['retention'])), row['method'], mae, angle,
            100 * row['failure_rate'], 100 * row['invalid_rate'], row['sample_count']))
    lines += ['', '**Decision: %s**' % summary['decision'], '',
              'Frame win rate: %.2f%%' % (100 * summary['frame_win_rate'])]
    (output_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def frame_paths(velodyne_dir, split_file=None, max_frames=100):
    if split_file:
        ids = [line.strip() for line in split_file.read_text(encoding='utf-8').splitlines()
               if line.strip()]
        paths = [velodyne_dir / (frame_id + '.bin') for frame_id in ids]
        paths = [path for path in paths if path.is_file()]
    else:
        paths = sorted(velodyne_dir.glob('*.bin'))
    return paths[:max_frames] if max_frames is not None else paths


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kitti_root', type=Path, default=Path('E:/litianhong/kitti'))
    parser.add_argument('--velodyne_dir', type=Path)
    parser.add_argument('--ground_dir', type=Path)
    parser.add_argument('--split_file', type=Path)
    parser.add_argument('--output_dir', type=Path,
                        default=Path('output/road_completion_r0'))
    parser.add_argument('--max_frames', type=int, default=100)
    parser.add_argument('--retention_rates', type=float, nargs='+',
                        default=(0.10, 0.20, 0.30))
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20260927)
    parser.add_argument('--min_full_points', type=int, default=20)
    parser.add_argument('--regularization', type=float, default=2.0)
    parser.add_argument('--failure_threshold', type=float, default=0.20)
    return parser.parse_args()


def main():
    args = parse_args()
    velodyne_dir = args.velodyne_dir or args.kitti_root / 'training' / 'velodyne'
    ground_dir = args.ground_dir or args.kitti_root / 'training' / 'ground_patchworkpp'
    paths = frame_paths(velodyne_dir, args.split_file, args.max_frames)
    if not paths:
        raise FileNotFoundError('no KITTI .bin files found in %s' % velodyne_dir)
    rates = tuple(sorted(set(float(rate) for rate in args.retention_rates)))
    if any(rate <= 0.0 or rate > 1.0 for rate in rates):
        raise ValueError('retention rates must be in (0, 1]')
    rng = np.random.RandomState(args.seed)
    rows, sources = [], defaultdict(int)
    for index, path in enumerate(paths, 1):
        road_points, source = load_road_points(
            path, ground_dir, (5.0, 70.0, -8.0, 8.0), (5.0, 2.0))
        sources[source] += 1
        frame_rows = evaluate_frame(
            path.stem, road_points, rates, args.repeats, rng,
            min_full_points=args.min_full_points,
            failure_threshold=args.failure_threshold,
            regularization=args.regularization)
        rows.extend(frame_rows)
        print('[%d/%d] %s road_points=%d trials=%d source=%s' % (
            index, len(paths), path.stem, len(road_points), len(frame_rows), source))
    summary = summarize(rows, failure_threshold=args.failure_threshold)
    summary['requested_frame_count'] = len(paths)
    summary['ground_sources'] = dict(sources)
    summary['seed'] = args.seed
    summary['repeats'] = args.repeats
    write_outputs(args.output_dir, rows, summary)
    print(json.dumps({'status': summary['status'], 'decision': summary['decision'],
                      'frame_count': summary['frame_count'],
                      'trial_count': len(rows)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
