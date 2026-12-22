"""VP-GP-P0: diagnose virtual-point geometry when Fusion harms XY.

This is a frozen, read-only diagnostic.  It uses the existing V6 proposal
export and the pre-StVD ``velodyne_depth`` points.  Points are always selected
with a 1.2x initial proposal; Fusion/P/GT boxes never affect point selection.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .screen_road_cues import (
    binary_auc, distance_slice, heights_above_road, resolve_road_plane,
    source_masks,
)


FEATURE_NAMES = (
    'vp_count',
    'vp_mad_u_norm',
    'vp_mad_v_norm',
    'vp_mad_z_norm',
    'vp_shell_ratio',
    'vp_mad_range_m',
    'vp_range_span90_m',
    'vp_lidar_nn_median_m',
    'vp_lidar_nn_p90_m',
    'vp_lidar_centroid_xy_gap_m',
    'vp_road_height_mad_m',
    'vp_below_road_ratio',
)

DISTANCE_SLICES = ('0-15m', '15-30m', '30-45m', '45m+')


def parse_seed_bundle(text):
    if '=' not in text:
        raise argparse.ArgumentTypeError('expected NAME=PROPOSALS_NPZ')
    name, path = text.split('=', 1)
    if not name or not path:
        raise argparse.ArgumentTypeError('expected NAME=PROPOSALS_NPZ')
    return name, Path(path)


def load_export(path):
    required = (
        'frame_id', 'proposal_id', 'valid', 'matched', 'gt_index', 'gain',
        'initial_rois', 'boxes_f', 'boxes_p', 'scores_f_inference',
        'proposal_scores', 'iou_f', 'iou_pxy', 'distance', 'seed',
    )
    with np.load(path, allow_pickle=False) as data:
        missing = [name for name in required if name not in data.files]
        if missing:
            raise KeyError('%s misses keys: %s' % (path, missing))
        export = {name: data[name] for name in required}
    shape = export['valid'].shape
    for name in ('matched', 'gt_index', 'gain', 'scores_f_inference',
                 'proposal_scores', 'iou_f', 'iou_pxy', 'distance'):
        if export[name].shape != shape:
            raise ValueError('%s shape does not match valid' % name)
    for name in ('initial_rois', 'boxes_f', 'boxes_p'):
        if export[name].shape != shape + (7,):
            raise ValueError('%s shape does not match valid boxes' % name)
    if len(export['frame_id']) != shape[0]:
        raise ValueError('frame_id does not align with proposals')
    expected_gain = export['iou_pxy'] - export['iou_f']
    check = export['valid'] & export['matched'] & np.isfinite(export['gain'])
    if np.any(check) and not np.allclose(
            export['gain'][check], expected_gain[check], atol=1e-6):
        raise ValueError('gain is not iou_pxy - iou_f')
    return export


def local_coordinates(points_xyz, box):
    offset = np.asarray(points_xyz, dtype=np.float64) - np.asarray(box[:3])
    cosine, sine = math.cos(float(box[6])), math.sin(float(box[6]))
    u = cosine * offset[:, 0] + sine * offset[:, 1]
    v = -sine * offset[:, 0] + cosine * offset[:, 1]
    return np.column_stack((u, v, offset[:, 2]))


def scaled_box_mask(points_xyz, box, scale):
    local = local_coordinates(points_xyz, box)
    half = np.asarray(box[3:6], dtype=np.float64) * (float(scale) / 2.0)
    return np.all(np.abs(local) <= half, axis=1)


def mad(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return float('nan')
    center = np.median(values)
    return float(np.median(np.abs(values - center)))


def _safe_ratio(numerator, denominator):
    return float(numerator) / denominator if denominator else float('nan')


def local_road_heights(points_xyz, fallback_heights, ground_xyz, center_xy,
                       radius=5.0, min_points=6):
    """Fit z=ax+by+c to nearby real-LiDAR road inliers in LiDAR space."""
    ground_xyz = np.asarray(ground_xyz, dtype=np.float64)
    if len(ground_xyz):
        distance = np.linalg.norm(
            ground_xyz[:, :2] - np.asarray(center_xy, dtype=np.float64), axis=1)
        local = ground_xyz[distance <= radius]
    else:
        local = np.empty((0, 3), dtype=np.float64)
    if len(local) < min_points:
        return np.asarray(fallback_heights, dtype=np.float64), len(local), False
    design = np.column_stack((local[:, 0], local[:, 1], np.ones(len(local))))
    coefficients = np.linalg.lstsq(design, local[:, 2], rcond=None)[0]
    xyz = np.asarray(points_xyz, dtype=np.float64)
    predicted_z = (coefficients[0] * xyz[:, 0]
                   + coefficients[1] * xyz[:, 1] + coefficients[2])
    return xyz[:, 2] - predicted_z, len(local), True


def proposal_features(points, point_heights, initial_box):
    """Compute the preregistered 12 features inside a 1.2x initial box."""
    inside_12 = scaled_box_mask(points[:, :3], initial_box, 1.2)
    inside_10 = scaled_box_mask(points[:, :3], initial_box, 1.0)
    virtual_source, lidar_source = source_masks(points)
    virtual = inside_12 & virtual_source
    lidar = inside_12 & lidar_source
    virtual_xyz = np.asarray(points[virtual, :3], dtype=np.float64)
    lidar_xyz = np.asarray(points[lidar, :3], dtype=np.float64)
    count = len(virtual_xyz)

    local = local_coordinates(virtual_xyz, initial_box)
    dims = np.asarray(initial_box[3:6], dtype=np.float64)
    ranges = np.linalg.norm(virtual_xyz[:, :2], axis=1) if count else np.empty(0)
    shell_count = int(np.count_nonzero(virtual & ~inside_10))

    nn_median = nn_p90 = centroid_gap = float('nan')
    if count and len(lidar_xyz):
        from scipy.spatial import cKDTree
        distances = cKDTree(lidar_xyz).query(virtual_xyz, k=1)[0]
        nn_median = float(np.median(distances))
        nn_p90 = float(np.percentile(distances, 90))
        centroid_gap = float(np.linalg.norm(
            virtual_xyz[:, :2].mean(axis=0) - lidar_xyz[:, :2].mean(axis=0)))

    virtual_heights = np.asarray(point_heights[virtual], dtype=np.float64)
    return {
        'vp_count': int(count),
        'vp_mad_u_norm': mad(local[:, 0]) / dims[0] if count else float('nan'),
        'vp_mad_v_norm': mad(local[:, 1]) / dims[1] if count else float('nan'),
        'vp_mad_z_norm': mad(local[:, 2]) / dims[2] if count else float('nan'),
        'vp_shell_ratio': _safe_ratio(shell_count, count),
        'vp_mad_range_m': mad(ranges),
        'vp_range_span90_m': (float(np.percentile(ranges, 90)
                                    - np.percentile(ranges, 10))
                              if count else float('nan')),
        'vp_lidar_nn_median_m': nn_median,
        'vp_lidar_nn_p90_m': nn_p90,
        'vp_lidar_centroid_xy_gap_m': centroid_gap,
        'vp_road_height_mad_m': mad(virtual_heights),
        'vp_below_road_ratio': _safe_ratio(
            int(np.count_nonzero(virtual_heights < -0.2)), count),
    }


def group_name(gain, threshold):
    if gain > threshold:
        return 'H'
    if gain < -threshold:
        return 'B'
    return 'N'


def spearman(values, gains):
    finite = np.isfinite(values) & np.isfinite(gains)
    if int(finite.sum()) < 3:
        return float('nan')
    from scipy.stats import spearmanr
    result = spearmanr(values[finite], gains[finite])
    return float(result[0])


def cluster_bootstrap_median(rows, feature, group, threshold, rng, repeats):
    selected = [row for row in rows
                if group_name(row['xy_gain'], threshold) == group
                and np.isfinite(row[feature])]
    if not selected:
        return float('nan'), float('nan')
    by_frame = defaultdict(list)
    for row in selected:
        by_frame[row['frame_id']].append(float(row[feature]))
    frames = list(by_frame)
    if len(frames) < 2 or repeats <= 0:
        value = float(np.median([row[feature] for row in selected]))
        return value, value
    estimates = np.empty(repeats, dtype=np.float64)
    for index in range(repeats):
        sampled = rng.choice(frames, len(frames), replace=True)
        values = []
        for frame in sampled:
            values.extend(by_frame[frame])
        estimates[index] = np.median(values)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def summarize_feature(rows, feature, threshold, bootstrap_repeats, rng):
    values = np.asarray([row[feature] for row in rows], dtype=np.float64)
    gains = np.asarray([row['xy_gain'] for row in rows], dtype=np.float64)
    finite = np.isfinite(values) & np.isfinite(gains)
    harmed = finite & (gains > threshold)
    beneficial = finite & (gains < -threshold)
    compare = harmed | beneficial
    auc = binary_auc(values[compare], harmed[compare]) if np.any(compare) else float('nan')
    result = {
        'feature': feature,
        'threshold': threshold,
        'finite_count': int(finite.sum()),
        'harmed_count': int(harmed.sum()),
        'neutral_count': int((finite & (np.abs(gains) <= threshold)).sum()),
        'beneficial_count': int(beneficial.sum()),
        'auc_higher_predicts_harm': float(auc),
        'direction_free_auc': float(max(auc, 1.0 - auc)) if np.isfinite(auc) else float('nan'),
        'direction': ('higher_is_harmful' if auc >= 0.5 else 'lower_is_harmful')
                     if np.isfinite(auc) else 'insufficient_data',
        'spearman_with_xy_gain': spearman(values, gains),
    }
    for label in ('H', 'N', 'B'):
        mask = finite & np.asarray([group_name(g, threshold) == label for g in gains])
        group_values = values[mask]
        prefix = {'H': 'harmed', 'N': 'neutral', 'B': 'beneficial'}[label]
        result[prefix + '_median'] = (float(np.median(group_values))
                                      if len(group_values) else float('nan'))
        result[prefix + '_q25'] = (float(np.percentile(group_values, 25))
                                   if len(group_values) else float('nan'))
        result[prefix + '_q75'] = (float(np.percentile(group_values, 75))
                                   if len(group_values) else float('nan'))
        low, high = cluster_bootstrap_median(
            rows, feature, label, threshold, rng, bootstrap_repeats)
        result[prefix + '_median_ci95_low'] = low
        result[prefix + '_median_ci95_high'] = high
    return result


def quintile_rows(rows, seed_name, feature, threshold):
    finite_rows = [row for row in rows
                   if np.isfinite(row[feature]) and np.isfinite(row['xy_gain'])]
    finite_rows.sort(key=lambda row: row[feature])
    output = []
    if not finite_rows:
        return output
    for bin_index, indices in enumerate(np.array_split(np.arange(len(finite_rows)), 5), 1):
        subset = [finite_rows[int(index)] for index in indices]
        values = np.asarray([row[feature] for row in subset], dtype=np.float64)
        gains = np.asarray([row['xy_gain'] for row in subset], dtype=np.float64)
        output.append({
            'seed_name': seed_name,
            'feature': feature,
            'quintile': bin_index,
            'count': len(subset),
            'feature_min': float(values.min()),
            'feature_max': float(values.max()),
            'feature_median': float(np.median(values)),
            'harmed_rate': float(np.mean(gains > threshold)),
            'median_xy_gain': float(np.median(gains)),
        })
    return output


def analyze_seed(seed_name, rows, threshold, severe_threshold,
                 bootstrap_repeats, rng):
    primary = [summarize_feature(rows, name, threshold, bootstrap_repeats, rng)
               for name in FEATURE_NAMES]
    severe = [summarize_feature(rows, name, severe_threshold, 0, rng)
              for name in FEATURE_NAMES]
    severe_map = {item['feature']: item for item in severe}
    distance_results = []
    for label in DISTANCE_SLICES:
        subset = [row for row in rows if row['distance_slice'] == label]
        for name in FEATURE_NAMES:
            item = summarize_feature(subset, name, threshold, 0, rng)
            item.update({'seed_name': seed_name, 'distance_slice': label,
                         'object_count': len(subset)})
            distance_results.append(item)
    quintiles = []
    for name in FEATURE_NAMES:
        quintiles.extend(quintile_rows(rows, seed_name, name, threshold))
    quintile_by_feature = defaultdict(list)
    for item in quintiles:
        quintile_by_feature[item['feature']].append(item)
    for item in primary:
        item['seed_name'] = seed_name
        item['severe_direction_free_auc'] = severe_map[item['feature']]['direction_free_auc']
        q = quintile_by_feature[item['feature']]
        item['quintile_harmed_rate_spearman'] = spearman(
            np.asarray([x['quintile'] for x in q], dtype=np.float64),
            np.asarray([x['harmed_rate'] for x in q], dtype=np.float64))
    return primary, distance_results, quintiles


def cross_seed_summary(feature_rows, distance_rows, seed_names):
    feature_index = {(row['seed_name'], row['feature']): row
                     for row in feature_rows}
    distance_index = {(row['seed_name'], row['feature'], row['distance_slice']): row
                      for row in distance_rows}
    output = []
    if len(seed_names) != 2:
        return output
    for feature in FEATURE_NAMES:
        a = feature_index[(seed_names[0], feature)]
        b = feature_index[(seed_names[1], feature)]
        direction_consistent = a['direction'] == b['direction'] != 'insufficient_data'
        sign = 1.0 if a['direction'] == 'higher_is_harmful' else -1.0
        far_consistent = True
        for seed_name in seed_names:
            for distance in ('30-45m', '45m+'):
                row = distance_index[(seed_name, feature, distance)]
                auc = row['auc_higher_predicts_harm']
                far_consistent = far_consistent and np.isfinite(auc) and sign * (auc - 0.5) >= 0
        continuous_consistent = (
            np.isfinite(a['spearman_with_xy_gain'])
            and np.isfinite(b['spearman_with_xy_gain'])
            and sign * a['spearman_with_xy_gain'] > 0
            and sign * b['spearman_with_xy_gain'] > 0)
        monotonic_consistent = (
            np.isfinite(a['quintile_harmed_rate_spearman'])
            and np.isfinite(b['quintile_harmed_rate_spearman'])
            and sign * a['quintile_harmed_rate_spearman'] >= 0.7
            and sign * b['quintile_harmed_rate_spearman'] >= 0.7)
        auc_gate = min(a['direction_free_auc'], b['direction_free_auc']) >= 0.60
        severe_gate = (min(a['severe_direction_free_auc'], b['severe_direction_free_auc']) >= 0.60
                       and max(a['severe_direction_free_auc'], b['severe_direction_free_auc']) >= 0.65)
        passed = all((direction_consistent, auc_gate, severe_gate, far_consistent,
                      continuous_consistent, monotonic_consistent))
        output.append({
            'feature': feature,
            seed_names[0] + '_auc': a['auc_higher_predicts_harm'],
            seed_names[1] + '_auc': b['auc_higher_predicts_harm'],
            seed_names[0] + '_auc_star': a['direction_free_auc'],
            seed_names[1] + '_auc_star': b['direction_free_auc'],
            seed_names[0] + '_severe_auc_star': a['severe_direction_free_auc'],
            seed_names[1] + '_severe_auc_star': b['severe_direction_free_auc'],
            seed_names[0] + '_spearman': a['spearman_with_xy_gain'],
            seed_names[1] + '_spearman': b['spearman_with_xy_gain'],
            'direction': a['direction'] if direction_consistent else 'inconsistent',
            'direction_consistent': bool(direction_consistent),
            'far_distance_direction_consistent': bool(far_consistent),
            'continuous_direction_consistent': bool(continuous_consistent),
            'quintile_monotonic': bool(monotonic_consistent),
            'passes_preregistered_gate': bool(passed),
        })
    return output


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plots(quintiles, output_dir, gain_threshold):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plot_dir = output_dir / 'plots'
    plot_dir.mkdir(parents=True, exist_ok=True)
    seed_names = list(dict.fromkeys(row['seed_name'] for row in quintiles))
    for feature in FEATURE_NAMES:
        figure, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        for seed_name in seed_names:
            rows = [row for row in quintiles
                    if row['seed_name'] == seed_name and row['feature'] == feature]
            x = [row['quintile'] for row in rows]
            axes[0].plot(x, [row['harmed_rate'] for row in rows], marker='o', label=seed_name)
            axes[1].plot(x, [row['median_xy_gain'] for row in rows], marker='o', label=seed_name)
        axes[0].set_ylabel('P(xy_gain > %g)' % gain_threshold)
        axes[1].set_ylabel('median xy_gain')
        for axis in axes:
            axis.set_xlabel('feature quintile (low to high)')
            axis.set_xticks(range(1, 6))
            axis.grid(alpha=0.25)
        axes[0].legend()
        figure.suptitle(feature)
        figure.tight_layout()
        figure.savefig(plot_dir / (feature + '.png'), dpi=160)
        plt.close(figure)


def write_report(summary, cross_seed, path):
    lines = [
        '# VP-GP-P0 virtual-point geometry diagnosis', '',
        '- Point selection: 1.2x initial proposal only',
        '- Primary label: xy_gain > 0.01 (H), < -0.01 (B)',
        '- Severe label: |xy_gain| > 0.03',
        '- This is an association diagnosis, not an AP experiment or causal proof.', '',
        '| Feature | Seed A AUC* | Seed B AUC* | Direction | Far direction | Spearman | Monotonic | Gate |',
        '|---|---:|---:|---|---|---|---|---|',
    ]
    seed_names = summary['seed_names']
    for row in cross_seed:
        lines.append('| {feature} | {a:.4f} | {b:.4f} | {direction} | {far} | {continuous} | {mono} | {gate} |'.format(
            feature=row['feature'], a=row[seed_names[0] + '_auc_star'],
            b=row[seed_names[1] + '_auc_star'], direction=row['direction'],
            far=row['far_distance_direction_consistent'],
            continuous=row['continuous_direction_consistent'],
            mono=row['quintile_monotonic'], gate=row['passes_preregistered_gate']))
    lines.extend(['', 'Passed features: ' + (', '.join(summary['passed_features'])
                                             if summary['passed_features'] else 'none')])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed_bundle', action='append', type=parse_seed_bundle,
                        required=True, help='Repeat twice: NAME=PROPOSALS_NPZ')
    parser.add_argument('--kitti_root', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--gain_threshold', type=float, default=0.01)
    parser.add_argument('--severe_threshold', type=float, default=0.03)
    parser.add_argument('--plane_source', choices=('auto', 'file', 'lidar_ransac'),
                        default='auto')
    parser.add_argument('--ransac_iterations', type=int, default=96)
    parser.add_argument('--ransac_seed', type=int, default=20260920)
    parser.add_argument('--road_inlier_threshold', type=float, default=0.15)
    parser.add_argument('--road_local_radius', type=float, default=5.0)
    parser.add_argument('--bootstrap_repeats', type=int, default=500)
    parser.add_argument('--max_frames', type=int, default=None)
    parser.add_argument('--no_plots', action='store_true')
    parser.add_argument('--validate_only', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    if len(args.seed_bundle) != 2 or len(set(name for name, _ in args.seed_bundle)) != 2:
        raise ValueError('exactly two uniquely named --seed_bundle values are required')
    exports = [(name, path.resolve(), load_export(path.resolve()))
               for name, path in args.seed_bundle]
    base = args.kitti_root.resolve() / 'training'
    if args.validate_only:
        result = {
            'status': 'ready' if (base / 'velodyne_depth').is_dir()
                      and (base / 'calib').is_dir() else 'missing_required_inputs',
            'seed_bundles': [{'name': name, 'path': str(path),
                              'shape': list(export['valid'].shape),
                              'matched_count': int((export['valid'] & export['matched']).sum())}
                             for name, path, export in exports],
            'kitti_training_root': str(base),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    from pcdet.utils.calibration_kitti import Calibration

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    all_rows = []
    failures = []
    for seed_name, proposal_path, export in exports:
        frame_limit = len(export['frame_id']) if args.max_frames is None else min(
            len(export['frame_id']), args.max_frames)
        for frame_index in range(frame_limit):
            frame_id = str(export['frame_id'][frame_index])
            selected = export['valid'][frame_index] & export['matched'][frame_index]
            selected &= np.isfinite(export['gain'][frame_index])
            if not np.any(selected):
                continue
            point_path = base / 'velodyne_depth' / (frame_id + '.npy')
            calib_path = base / 'calib' / (frame_id + '.txt')
            plane_path = base / 'planes' / (frame_id + '.txt')
            if not point_path.is_file() or not calib_path.is_file():
                failures.append({'seed_name': seed_name, 'frame_id': frame_id,
                                 'reason': 'missing points or calibration'})
                continue
            try:
                points = np.load(point_path, allow_pickle=False).astype(np.float32, copy=False)
                source_masks(points)
                calibration = Calibration(calib_path)
                plane, road_context, plane_source = resolve_road_plane(
                    points, calibration, plane_path, args.plane_source,
                    np.random.RandomState(args.ransac_seed + int(frame_id)),
                    ransac_iterations=args.ransac_iterations,
                    inlier_threshold=args.road_inlier_threshold)
                heights = heights_above_road(
                    calibration.lidar_to_rect(points[:, :3]), plane)
                from scipy.spatial import cKDTree
                point_tree = cKDTree(points[:, :2])
                for proposal_index in np.flatnonzero(selected):
                    box = export['initial_rois'][frame_index, proposal_index]
                    # Exact 1.2x-box filtering follows this cheap circular prune.
                    radius = 0.6 * float(np.hypot(box[3], box[4]))
                    candidate_index = np.asarray(
                        point_tree.query_ball_point(box[:2], radius),
                        dtype=np.int64)
                    candidate_heights, local_road_count, used_local_road = local_road_heights(
                        points[candidate_index, :3], heights[candidate_index],
                        road_context['ground_xyz'], box[:2],
                        radius=args.road_local_radius)
                    features = proposal_features(
                        points[candidate_index], candidate_heights, box)
                    gain = float(export['gain'][frame_index, proposal_index])
                    row = {
                        'seed_name': seed_name,
                        'detector_seed': int(export['seed']),
                        'frame_id': frame_id,
                        'proposal_index': int(proposal_index),
                        'proposal_id': int(export['proposal_id'][frame_index, proposal_index]),
                        'gt_index': int(export['gt_index'][frame_index, proposal_index]),
                        'distance_m': float(export['distance'][frame_index, proposal_index]),
                        'distance_slice': distance_slice(
                            float(export['distance'][frame_index, proposal_index])),
                        'xy_gain': gain,
                        'primary_group': group_name(gain, args.gain_threshold),
                        'severe_group': group_name(gain, args.severe_threshold),
                        'iou_f': float(export['iou_f'][frame_index, proposal_index]),
                        'iou_pxy': float(export['iou_pxy'][frame_index, proposal_index]),
                        'initial_score': float(export['proposal_scores'][frame_index, proposal_index]),
                        'fusion_score': float(export['scores_f_inference'][frame_index, proposal_index]),
                        'road_plane_source': plane_source,
                        'road_height_source': ('local_lidar_svd' if used_local_road
                                               else 'frame_plane_fallback'),
                        'road_local_point_count': int(local_road_count),
                        **features,
                    }
                    all_rows.append(row)
            except Exception as error:
                failures.append({'seed_name': seed_name, 'frame_id': frame_id,
                                 'reason': str(error)})
    if not all_rows:
        raise RuntimeError('no proposal rows produced')

    feature_rows, distance_rows, quintiles = [], [], []
    rng = np.random.RandomState(20260920)
    seed_names = [item[0] for item in exports]
    for seed_name in seed_names:
        rows = [row for row in all_rows if row['seed_name'] == seed_name]
        primary, distance, seed_quintiles = analyze_seed(
            seed_name, rows, args.gain_threshold, args.severe_threshold,
            args.bootstrap_repeats, rng)
        feature_rows.extend(primary)
        distance_rows.extend(distance)
        quintiles.extend(seed_quintiles)
    cross_seed = cross_seed_summary(feature_rows, distance_rows, seed_names)
    passed = [row['feature'] for row in cross_seed if row['passes_preregistered_gate']]

    write_csv(output_dir / 'per_proposal.csv', all_rows)
    write_csv(output_dir / 'feature_summary.csv', feature_rows)
    write_csv(output_dir / 'distance_summary.csv', distance_rows)
    write_csv(output_dir / 'quintiles.csv', quintiles)
    write_csv(output_dir / 'cross_seed_summary.csv', cross_seed)
    write_csv(output_dir / 'failed_frames.csv', failures)
    if not args.no_plots:
        make_plots(quintiles, output_dir, args.gain_threshold)
    summary = {
        'status': 'complete' if not failures else 'partial',
        'experiment': 'VP-GP-P0',
        'seed_names': seed_names,
        'proposal_counts': {name: sum(row['seed_name'] == name for row in all_rows)
                            for name in seed_names},
        'group_counts': {name: {
            group: sum(row['seed_name'] == name and row['primary_group'] == group
                       for row in all_rows) for group in ('H', 'N', 'B')}
            for name in seed_names},
        'gain_threshold': args.gain_threshold,
        'severe_threshold': args.severe_threshold,
        'point_selection': 'all VP/LiDAR inside 1.2x initial proposal',
        'selection': 'all valid matched proposals with finite xy_gain',
        'xy_gain_definition': 'iou_pxy - iou_f from frozen proposal export',
        'feature_names': list(FEATURE_NAMES),
        'bootstrap': 'frame-cluster bootstrap of group medians',
        'bootstrap_repeats': args.bootstrap_repeats,
        'failed_frame_count': len(failures),
        'failed_frames_first_20': failures[:20],
        'passed_features': passed,
        'gate_note': ('Project go/no-go heuristic from the preregistered plan; '
                      'not a field-standard statistical threshold.'),
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, cross_seed, output_dir / 'report.md')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
