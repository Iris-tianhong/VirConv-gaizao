"""Screen whether road cues identify proposals whose Fusion XY is harmful.

This is a read-only, no-training experiment.  It joins the existing V6-P1
proposal export with KITTI road planes and pre-StVD ``velodyne_depth`` points.
No detector source file or checkpoint is changed.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


PRIMARY_ROAD_FEATURES = (
    'virtual_road_anomaly_ratio',
    'virtual_below_road_ratio',
    'virtual_ground_contact_ratio',
    'virtual_height_p10_m',
    'initial_bottom_abs_road_residual_m',
)


def source_masks(points):
    if points.ndim != 2 or points.shape[1] < 4:
        raise ValueError(f'point array must be (N, >=4), got {points.shape}')
    tags = points[:, -1]
    virtual = np.isclose(tags, 1.0)
    lidar = np.isclose(tags, 2.0)
    if np.any(~(virtual | lidar)):
        unknown = np.unique(tags[~(virtual | lidar)])[:10]
        raise ValueError(f'unknown source tags: {unknown.tolist()}')
    return virtual, lidar


def points_in_lidar_box(points_xyz, box, xy_margin=0.5, z_margin=0.25):
    """Mask points in an expanded [x,y,z,l,w,h,yaw] LiDAR box."""
    box = np.asarray(box, dtype=np.float64)
    if box.shape != (7,) or not np.isfinite(box).all() or np.any(box[3:6] <= 0):
        raise ValueError(f'invalid box: {box}')
    offset = np.asarray(points_xyz, dtype=np.float64) - box[:3]
    cosine, sine = math.cos(float(box[6])), math.sin(float(box[6]))
    local_x = cosine * offset[:, 0] + sine * offset[:, 1]
    local_y = -sine * offset[:, 0] + cosine * offset[:, 1]
    return (
        (np.abs(local_x) <= box[3] / 2 + xy_margin)
        & (np.abs(local_y) <= box[4] / 2 + xy_margin)
        & (np.abs(offset[:, 2]) <= box[5] / 2 + z_margin)
    )


def read_road_plane(path):
    lines = path.read_text(encoding='utf-8').splitlines()
    if len(lines) < 4:
        raise ValueError(f'invalid KITTI road-plane file: {path}')
    plane = np.asarray([float(value) for value in lines[3].split()], dtype=np.float64)
    if plane.shape != (4,) or not np.isfinite(plane).all():
        raise ValueError(f'invalid road plane in {path}: {plane}')
    if plane[1] > 0:
        plane = -plane
    norm = np.linalg.norm(plane[:3])
    if norm <= 0:
        raise ValueError(f'zero road-plane normal in {path}')
    return plane / norm


def heights_above_road(points_rect, plane):
    points_rect = np.asarray(points_rect, dtype=np.float64)
    return points_rect @ plane[:3] + plane[3]


def ground_candidate_mask(points_xyz, lateral_limit=15.0,
                          forward_range=(0.0, 70.4),
                          lidar_z_range=(-3.0, -0.8)):
    """Conservative KITTI ground candidates in LiDAR coordinates."""
    xyz = np.asarray(points_xyz, dtype=np.float64)
    return (
        (xyz[:, 0] >= forward_range[0])
        & (xyz[:, 0] <= forward_range[1])
        & (np.abs(xyz[:, 1]) <= lateral_limit)
        & (xyz[:, 2] >= lidar_z_range[0])
        & (xyz[:, 2] <= lidar_z_range[1])
    )


def _plane_from_three_points(points):
    edge_a = points[1] - points[0]
    edge_b = points[2] - points[0]
    normal = np.cross(edge_a, edge_b)
    norm = np.linalg.norm(normal)
    if norm < 1e-8:
        return None
    normal /= norm
    if normal[1] > 0:
        normal = -normal
    return np.r_[normal, -normal.dot(points[0])]


def _refit_plane_svd(points):
    center = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - center, full_matrices=False)
    normal = vh[-1]
    if normal[1] > 0:
        normal = -normal
    return np.r_[normal, -normal.dot(center)]


def ransac_ground_plane(points_rect, rng, iterations=96,
                        inlier_threshold=0.15, max_tilt_degrees=20.0,
                        max_fit_points=4000):
    """Fit a camera-rect ground plane; camera Y is the vertical axis."""
    points_rect = np.asarray(points_rect, dtype=np.float64)
    if len(points_rect) < 3:
        raise ValueError('at least three real-LiDAR ground candidates are required')
    if len(points_rect) > max_fit_points:
        choice = rng.choice(len(points_rect), max_fit_points, replace=False)
        fit_points = points_rect[choice]
    else:
        fit_points = points_rect
    min_vertical_component = math.cos(math.radians(max_tilt_degrees))
    best_inliers = None
    best_median = float('inf')
    for _ in range(iterations):
        sample = fit_points[rng.choice(len(fit_points), 3, replace=False)]
        plane = _plane_from_three_points(sample)
        if plane is None or abs(plane[1]) < min_vertical_component:
            continue
        residual = np.abs(heights_above_road(fit_points, plane))
        inliers = residual <= inlier_threshold
        count = int(inliers.sum())
        median = float(np.median(residual[inliers])) if count else float('inf')
        if (best_inliers is None or count > int(best_inliers.sum())
                or (count == int(best_inliers.sum()) and median < best_median)):
            best_inliers, best_median = inliers, median
    if best_inliers is None or int(best_inliers.sum()) < 3:
        raise RuntimeError('RANSAC could not find a near-horizontal ground plane')
    plane = _refit_plane_svd(fit_points[best_inliers])
    if abs(plane[1]) < min_vertical_component:
        raise RuntimeError('refitted ground plane exceeds maximum tilt')
    return plane


def road_context_for_plane(points, calibration, plane, inlier_threshold=0.15):
    """Measure plane support using real LiDAR only."""
    _, lidar_mask = source_masks(points)
    candidate = lidar_mask & ground_candidate_mask(points[:, :3])
    candidate_xyz = points[candidate, :3]
    if not len(candidate_xyz):
        return {
            'candidate_count': 0, 'inlier_count': 0,
            'inlier_ratio': float('nan'), 'fit_rmse_m': float('nan'),
            'ground_xyz': np.empty((0, 3), dtype=np.float64),
        }
    candidate_rect = calibration.lidar_to_rect(candidate_xyz)
    residual = np.abs(heights_above_road(candidate_rect, plane))
    inliers = residual <= inlier_threshold
    return {
        'candidate_count': int(len(candidate_xyz)),
        'inlier_count': int(inliers.sum()),
        'inlier_ratio': float(inliers.mean()),
        'fit_rmse_m': (float(np.sqrt(np.mean(residual[inliers] ** 2)))
                       if np.any(inliers) else float('nan')),
        'ground_xyz': candidate_xyz[inliers],
    }


def resolve_road_plane(points, calibration, plane_path, plane_source, rng,
                       ransac_iterations=96, inlier_threshold=0.15):
    """Use a file plane when requested/available, otherwise real-LiDAR RANSAC."""
    use_file = plane_source == 'file' or (
        plane_source == 'auto' and plane_path.is_file())
    if use_file:
        if not plane_path.is_file():
            raise FileNotFoundError(f'missing road plane: {plane_path}')
        plane = read_road_plane(plane_path)
        source = 'file'
    else:
        _, lidar_mask = source_masks(points)
        candidates = lidar_mask & ground_candidate_mask(points[:, :3])
        candidate_rect = calibration.lidar_to_rect(points[candidates, :3])
        plane = ransac_ground_plane(
            candidate_rect, rng, iterations=ransac_iterations,
            inlier_threshold=inlier_threshold)
        source = 'lidar_ransac'
    context = road_context_for_plane(
        points, calibration, plane, inlier_threshold=inlier_threshold)
    return plane, context, source


def box_bottom_road_residual(box, calibration, plane):
    bottom_lidar = np.asarray(box[:3], dtype=np.float64).copy()
    bottom_lidar[2] -= float(box[5]) / 2
    bottom_rect = calibration.lidar_to_rect(bottom_lidar.reshape(1, 3))[0]
    return float(heights_above_road(bottom_rect.reshape(1, 3), plane)[0])


def _safe_ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else float('nan')


def proposal_road_features(points, point_heights, initial_box, fusion_box,
                           p_box, calibration, plane, road_context,
                           xy_margin=0.5,
                           z_margin=0.25, below_tolerance=0.15,
                           contact_height=0.45, max_vehicle_height=2.8,
                           road_local_radius=5.0):
    virtual_mask, lidar_mask = source_masks(points)
    inside = points_in_lidar_box(points[:, :3], initial_box, xy_margin, z_margin)
    virtual = inside & virtual_mask
    lidar = inside & lidar_mask
    virtual_heights = point_heights[virtual]
    virtual_count = int(virtual.sum())
    lidar_count = int(lidar.sum())

    below = virtual_heights < -below_tolerance
    too_high = virtual_heights > max_vehicle_height
    contact = ((virtual_heights >= -below_tolerance)
               & (virtual_heights <= contact_height))

    virtual_xyz = points[virtual, :3]
    lidar_xyz = points[lidar, :3]
    centroid_gap = float('nan')
    if len(virtual_xyz) and len(lidar_xyz):
        centroid_gap = float(np.linalg.norm(
            np.median(virtual_xyz[:, :2], axis=0)
            - np.median(lidar_xyz[:, :2], axis=0)))

    ground_xyz = road_context['ground_xyz']
    if len(ground_xyz):
        road_xy_distance = np.linalg.norm(
            ground_xyz[:, :2] - np.asarray(initial_box[:2]), axis=1)
        nearest_road = float(road_xy_distance.min())
        local_road_count = int(np.count_nonzero(
            road_xy_distance <= road_local_radius))
    else:
        nearest_road = float('nan')
        local_road_count = 0

    return {
        'virtual_count': virtual_count,
        'lidar_count': lidar_count,
        'log1p_virtual_count': float(np.log1p(virtual_count)),
        'log1p_lidar_count': float(np.log1p(lidar_count)),
        'virtual_to_lidar_ratio': float(virtual_count / (lidar_count + 1)),
        'virtual_road_anomaly_ratio': _safe_ratio(
            int(np.count_nonzero(below | too_high)), virtual_count),
        'virtual_below_road_ratio': _safe_ratio(
            int(np.count_nonzero(below)), virtual_count),
        'virtual_ground_contact_ratio': _safe_ratio(
            int(np.count_nonzero(contact)), virtual_count),
        'virtual_height_p10_m': (float(np.percentile(virtual_heights, 10))
                                 if virtual_count else float('nan')),
        'virtual_height_median_m': (float(np.median(virtual_heights))
                                    if virtual_count else float('nan')),
        'virtual_lidar_centroid_xy_gap_m': centroid_gap,
        'road_candidate_count': road_context['candidate_count'],
        'road_inlier_count': road_context['inlier_count'],
        'road_inlier_ratio': road_context['inlier_ratio'],
        'road_fit_rmse_m': road_context['fit_rmse_m'],
        'road_local_point_count': local_road_count,
        'road_nearest_point_xy_distance_m': nearest_road,
        'initial_bottom_abs_road_residual_m': abs(box_bottom_road_residual(
            initial_box, calibration, plane)),
        'fusion_bottom_abs_road_residual_m': abs(box_bottom_road_residual(
            fusion_box, calibration, plane)),
        'p_bottom_abs_road_residual_m': abs(box_bottom_road_residual(
            p_box, calibration, plane)),
    }


def select_one_proposal_per_gt(export):
    """Select the highest Fusion-score matched proposal for each frame/GT."""
    selected = []
    frame_ids = export['frame_id']
    for frame_index, frame_id in enumerate(frame_ids):
        groups = defaultdict(list)
        valid = export['valid'][frame_index] & export['matched'][frame_index]
        for proposal_index in np.flatnonzero(valid):
            groups[int(export['gt_index'][frame_index, proposal_index])].append(
                int(proposal_index))
        for gt_index, candidates in groups.items():
            scores = export['scores_f_inference'][frame_index, candidates]
            best = candidates[int(np.argmax(scores))]
            selected.append((frame_index, str(frame_id), best, gt_index))
    return selected


def binary_auc(values, labels):
    """AUC with average ranks for ties; labels must contain both classes."""
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    order = np.argsort(values, kind='mergesort')
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2
        start = stop
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if not positives or not negatives:
        return float('nan')
    rank_sum = float(ranks[labels].sum())
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def summarize_feature(rows, feature, gain_threshold):
    values = np.asarray([row[feature] for row in rows], dtype=np.float64)
    gains = np.asarray([row['xy_gain'] for row in rows], dtype=np.float64)
    finite = np.isfinite(values) & np.isfinite(gains)
    harmed = finite & (gains > gain_threshold)
    beneficial = finite & (gains < -gain_threshold)
    keep = harmed | beneficial
    if harmed.sum() < 2 or beneficial.sum() < 2:
        return {'feature': feature, 'finite_count': int(finite.sum()),
                'harmed_count': int(harmed.sum()),
                'beneficial_count': int(beneficial.sum())}
    h, b = values[harmed], values[beneficial]
    pooled_variance = ((h.var(ddof=1) + b.var(ddof=1)) / 2)
    smd = ((h.mean() - b.mean()) / math.sqrt(pooled_variance)
           if pooled_variance > 0 else 0.0)
    auc = binary_auc(values[keep], harmed[keep])
    return {
        'feature': feature,
        'finite_count': int(finite.sum()),
        'harmed_count': int(harmed.sum()),
        'beneficial_count': int(beneficial.sum()),
        'harmed_mean': float(h.mean()),
        'harmed_median': float(np.median(h)),
        'beneficial_mean': float(b.mean()),
        'beneficial_median': float(np.median(b)),
        'standardized_mean_difference_h_minus_b': float(smd),
        'auc_higher_value_predicts_harm': float(auc),
        'direction_free_auc': float(max(auc, 1 - auc)),
        'association_direction': 'higher_is_harmful' if auc >= 0.5 else 'lower_is_harmful',
    }


def distance_slice(distance):
    if distance < 15:
        return '0-15m'
    if distance < 30:
        return '15-30m'
    if distance < 45:
        return '30-45m'
    return '45m+'


def validate_export(export):
    required = ('frame_id', 'valid', 'matched', 'gt_index', 'gain',
                'initial_rois', 'boxes_f', 'boxes_p', 'scores_f_inference',
                'distance')
    missing = [key for key in required if key not in export.files]
    if missing:
        raise KeyError(f'proposal export misses keys: {missing}')
    shape = export['valid'].shape
    for key in ('matched', 'gt_index', 'gain', 'scores_f_inference', 'distance'):
        if export[key].shape != shape:
            raise ValueError(f'{key} shape {export[key].shape} != {shape}')
    for key in ('initial_rois', 'boxes_f', 'boxes_p'):
        if export[key].shape != shape + (7,):
            raise ValueError(f'{key} shape {export[key].shape} != {shape + (7,)}')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proposal_npz', type=Path, required=True)
    parser.add_argument('--kitti_root', type=Path, required=True,
                        help='Root containing training/{velodyne_depth,calib,planes}.')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--gain_threshold', type=float, default=0.005,
                        help='IoU gain magnitude separating harmed/beneficial subsets.')
    parser.add_argument('--sensitivity_thresholds', type=float, nargs='*',
                        default=[0.01, 0.03],
                        help='Additional |XY IoU gain| thresholds to report.')
    parser.add_argument('--plane_source', choices=('auto', 'file', 'lidar_ransac'),
                        default='auto',
                        help='auto uses a plane file when present, otherwise real LiDAR.')
    parser.add_argument('--ransac_iterations', type=int, default=96)
    parser.add_argument('--ransac_seed', type=int, default=20260917)
    parser.add_argument('--road_inlier_threshold', type=float, default=0.15)
    parser.add_argument('--road_local_radius', type=float, default=5.0)
    parser.add_argument('--xy_margin', type=float, default=0.5)
    parser.add_argument('--z_margin', type=float, default=0.25)
    parser.add_argument('--max_frames', type=int, default=None)
    parser.add_argument('--validate_only', action='store_true')
    return parser.parse_args()


def write_report(summary, path):
    lines = [
        '# V7 road-cue screening', '',
        f"- Objects: {summary['object_count']}",
        f"- Harm threshold: |XY IoU gain| > {summary['gain_threshold']}",
        f"- Missing input frames: {summary['missing_frame_count']}", '',
        f"- Ground-fit failure frames: {summary['ground_fit_failure_count']}", '',
        '| Feature | Harmed | Beneficial | SMD (H-B) | AUC | Direction |',
        '|---|---:|---:|---:|---:|---|',
    ]
    for row in summary['feature_summary']:
        lines.append('| {feature} | {harmed_count} | {beneficial_count} | {smd} | {auc} | {direction} |'.format(
            feature=row['feature'], harmed_count=row['harmed_count'],
            beneficial_count=row['beneficial_count'],
            smd=f"{row.get('standardized_mean_difference_h_minus_b', float('nan')):.4f}",
            auc=f"{row.get('auc_higher_value_predicts_harm', float('nan')):.4f}",
            direction=row.get('association_direction', 'insufficient_data')))
    lines.extend(['', 'Interpretation: this is an association screen, not an AP result or causal proof.',
                  'Only proceed to a trained gate after the same cue is directionally consistent across seeds and distance slices.'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    args = parse_args()
    export = np.load(args.proposal_npz, allow_pickle=False)
    validate_export(export)
    # NpzFile is lazy and does not cache decompressed members.  Materialize only
    # the arrays used below so the per-frame loops never decompress them again.
    array_names = ('frame_id', 'valid', 'matched', 'gt_index', 'gain',
                   'initial_rois', 'boxes_f', 'boxes_p',
                   'scores_f_inference', 'distance')
    arrays = {name: export[name] for name in array_names}
    export.close()
    selected = select_one_proposal_per_gt(arrays)
    if args.max_frames is not None:
        allowed = set(str(x) for x in arrays['frame_id'][:args.max_frames])
        selected = [item for item in selected if item[1] in allowed]

    base = args.kitti_root.resolve() / 'training'
    input_directories = {
        name: base / name for name in ('velodyne_depth', 'calib', 'planes')
    }
    if args.validate_only:
        directory_status = {
            str(path): path.is_dir() for path in input_directories.values()
        }
        ready = (input_directories['velodyne_depth'].is_dir()
                 and input_directories['calib'].is_dir()
                 and (args.plane_source != 'file'
                      or input_directories['planes'].is_dir()))
        result = {
            'status': 'ready' if ready else 'missing_required_inputs',
            'ready_to_run': ready,
            'plane_source': args.plane_source,
            'proposal_shape': list(arrays['valid'].shape),
            'selected_unique_gt_count': len(selected),
            'input_directories': directory_status,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    from pcdet.utils.calibration_kitti import Calibration

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_by_frame = defaultdict(list)
    for item in selected:
        selected_by_frame[item[1]].append(item)

    if args.plane_source == 'auto':
        all_planes_exist = all(
            (base / 'planes' / f'{frame_id}.txt').is_file()
            for frame_id in selected_by_frame)
        effective_plane_source = 'file' if all_planes_exist else 'lidar_ransac'
    else:
        effective_plane_source = args.plane_source

    rows, missing_frames, ground_fit_failures = [], [], []
    plane_source_counts = defaultdict(int)
    for frame_id, frame_items in selected_by_frame.items():
        point_path = base / 'velodyne_depth' / f'{frame_id}.npy'
        calib_path = base / 'calib' / f'{frame_id}.txt'
        plane_path = base / 'planes' / f'{frame_id}.txt'
        required_files = [point_path, calib_path]
        if effective_plane_source == 'file':
            required_files.append(plane_path)
        if not all(path.is_file() for path in required_files):
            missing_frames.append(frame_id)
            continue
        points = np.load(point_path, allow_pickle=False).astype(np.float32, copy=False)
        calibration = Calibration(calib_path)
        try:
            frame_seed = args.ransac_seed + int(frame_id)
            plane, road_context, resolved_source = resolve_road_plane(
                points, calibration, plane_path, effective_plane_source,
                np.random.RandomState(frame_seed),
                ransac_iterations=args.ransac_iterations,
                inlier_threshold=args.road_inlier_threshold)
        except (RuntimeError, ValueError) as error:
            ground_fit_failures.append({
                'frame_id': frame_id, 'reason': str(error)})
            continue
        plane_source_counts[resolved_source] += 1
        points_rect = calibration.lidar_to_rect(points[:, :3])
        point_heights = heights_above_road(points_rect, plane)
        for frame_index, _, proposal_index, gt_index in frame_items:
            features = proposal_road_features(
                points, point_heights,
                arrays['initial_rois'][frame_index, proposal_index],
                arrays['boxes_f'][frame_index, proposal_index],
                arrays['boxes_p'][frame_index, proposal_index],
                calibration, plane, road_context, args.xy_margin,
                args.z_margin, road_local_radius=args.road_local_radius)
            distance = float(arrays['distance'][frame_index, proposal_index])
            row = {
                'frame_id': frame_id,
                'proposal_index': proposal_index,
                'gt_index': gt_index,
                'distance_m': distance,
                'distance_slice': distance_slice(distance),
                'xy_gain': float(arrays['gain'][frame_index, proposal_index]),
                'road_plane_source': resolved_source,
                **features,
            }
            rows.append(row)
    if not rows:
        raise RuntimeError(
            'no rows produced; check KITTI paths, source tags, and ground fitting')

    feature_names = [key for key in rows[0] if key not in {
        'frame_id', 'proposal_index', 'gt_index', 'distance_m',
        'distance_slice', 'xy_gain', 'road_plane_source'}]
    with (output_dir / 'per_object.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    thresholds = sorted(set([args.gain_threshold] + args.sensitivity_thresholds))
    sensitivity = {}
    for threshold in thresholds:
        all_at_threshold = [summarize_feature(rows, name, threshold)
                            for name in feature_names]
        by_distance_at_threshold = {}
        for label in ('0-15m', '15-30m', '30-45m', '45m+'):
            subset = [row for row in rows if row['distance_slice'] == label]
            by_distance_at_threshold[label] = {
                'object_count': len(subset),
                'feature_summary': [summarize_feature(subset, name, threshold)
                                    for name in feature_names] if subset else [],
            }
        sensitivity[str(threshold)] = {
            'feature_summary': all_at_threshold,
            'distance_slices': by_distance_at_threshold,
        }
    primary_result = sensitivity[str(args.gain_threshold)]
    all_summary = primary_result['feature_summary']
    by_distance = primary_result['distance_slices']
    primary = [row for row in all_summary if row['feature'] in PRIMARY_ROAD_FEATURES]
    strongest = max((row.get('direction_free_auc', 0.5) for row in primary), default=0.5)
    summary = {
        'status': 'complete',
        'proposal_npz': str(args.proposal_npz.resolve()),
        'kitti_root': str(args.kitti_root.resolve()),
        'object_count': len(rows),
        'missing_frame_count': len(missing_frames),
        'missing_frames_first_20': missing_frames[:20],
        'ground_fit_failure_count': len(ground_fit_failures),
        'ground_fit_failures_first_20': ground_fit_failures[:20],
        'road_plane_source_counts': dict(plane_source_counts),
        'requested_plane_source': args.plane_source,
        'effective_plane_source': effective_plane_source,
        'gain_threshold': args.gain_threshold,
        'sensitivity_thresholds': thresholds,
        'selection': 'highest Fusion inference score per (frame, GT)',
        'primary_road_features': list(PRIMARY_ROAD_FEATURES),
        'strongest_primary_direction_free_auc': strongest,
        'screen_signal': ('promising' if strongest >= 0.57 else
                          'weak_or_inconclusive'),
        'feature_summary': all_summary,
        'distance_slices': by_distance,
        'sensitivity_analysis': sensitivity,
        'caveat': 'Association screen only; confirm across seeds before training a gate.',
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, output_dir / 'report.md')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
