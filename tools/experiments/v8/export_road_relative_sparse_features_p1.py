"""Export label-blind sparse-evidence features for VP-GP-P1.

Every valid initial proposal is described using points inside its exact 1.2x
box.  The sidecar contains no GT labels, matches, gains, or refined boxes.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.experiments.v7.diagnose_vp_geometry_distortion import scaled_box_mask
from tools.experiments.v7.export_all_proposal_geometry import (
    load_label_blind_export, sha256_file)
from tools.experiments.v7.screen_road_cues import (
    resolve_road_plane, source_masks)


PERCENTILES = (10, 25, 50, 75, 90)
RAW_Z_EDGES = (-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0)
HEIGHT_BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0))

BASE_FEATURES = (
    'initial_score', 'box_x', 'box_y', 'box_z', 'box_l', 'box_w',
    'box_h', 'box_yaw', 'log1p_vp_count', 'log1p_lidar_count',
)
RAW_FEATURES = tuple(
    ['vp_raw_z_p%d' % value for value in PERCENTILES]
    + ['lidar_raw_z_p%d' % value for value in PERCENTILES]
    + ['vp_raw_z_bin_%d' % index for index in range(len(RAW_Z_EDGES) - 1)]
    + ['lidar_raw_z_bin_%d' % index for index in range(len(RAW_Z_EDGES) - 1)])
ROAD_FEATURES = tuple(
    ['vp_road_h_p%d' % value for value in PERCENTILES]
    + ['lidar_road_h_p%d' % value for value in PERCENTILES]
    + ['vp_road_h_bin_%d' % index for index in range(len(HEIGHT_BINS))]
    + ['lidar_road_h_bin_%d' % index for index in range(len(HEIGHT_BINS))]
    + [
        'box_bottom_road_height', 'road_slope_x', 'road_slope_y',
        'log1p_road_footprint_count', 'road_footprint_density',
        'road_nearest_xy_m', 'log1p_road_local_count', 'road_local_fit_rmse_m',
        'road_local_fit_used',
    ])
FEATURE_NAMES = BASE_FEATURES + RAW_FEATURES + ROAD_FEATURES


def percentiles(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return [float('nan')] * len(PERCENTILES)
    return [float(value) for value in np.percentile(values, PERCENTILES)]


def interval_ratios(values, intervals):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return [float('nan')] * len(intervals)
    return [float(np.mean((values >= low) & (values < high)))
            for low, high in intervals]


def edge_histogram(values, edges):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return [float('nan')] * (len(edges) - 1)
    counts = np.histogram(values, bins=np.asarray(edges, dtype=np.float64))[0]
    return [float(value) / len(values) for value in counts]


def _fit_coefficients(points):
    points = np.asarray(points, dtype=np.float64)
    design = np.column_stack((points[:, 0], points[:, 1], np.ones(len(points))))
    coefficients = np.linalg.lstsq(design, points[:, 2], rcond=None)[0]
    residual = points[:, 2] - design.dot(coefficients)
    return coefficients, float(np.sqrt(np.mean(residual ** 2)))


def fit_road_model(ground_xyz, center_xy, radius=5.0, min_points=6,
                   global_coefficients=None, global_rmse=float('nan')):
    """Fit LiDAR z=ax+by+c locally, falling back to all road inliers."""
    ground = np.asarray(ground_xyz, dtype=np.float64)
    if len(ground) < 3 and global_coefficients is None:
        return None
    distance = (np.linalg.norm(ground[:, :2] - np.asarray(center_xy), axis=1)
                if len(ground) else np.empty(0))
    local = ground[distance <= radius] if len(ground) else ground
    used_local = len(local) >= min_points
    if used_local:
        coefficients, rmse = _fit_coefficients(local)
    elif global_coefficients is not None:
        coefficients, rmse = np.asarray(global_coefficients), float(global_rmse)
    else:
        coefficients, rmse = _fit_coefficients(ground)
    return {
        'coefficients': coefficients,
        'local_count': int(len(local)),
        'used_local': bool(used_local),
        'rmse': rmse,
    }


def road_height(xyz, coefficients):
    xyz = np.asarray(xyz, dtype=np.float64)
    predicted = (coefficients[0] * xyz[:, 0]
                 + coefficients[1] * xyz[:, 1] + coefficients[2])
    return xyz[:, 2] - predicted


def footprint_mask(points_xy, box, scale=1.2):
    points_xy = np.asarray(points_xy, dtype=np.float64)
    offset = points_xy - np.asarray(box[:2], dtype=np.float64)
    cosine, sine = np.cos(float(box[6])), np.sin(float(box[6]))
    local_x = cosine * offset[:, 0] + sine * offset[:, 1]
    local_y = -sine * offset[:, 0] + cosine * offset[:, 1]
    return ((np.abs(local_x) <= float(box[3]) * scale / 2.0)
            & (np.abs(local_y) <= float(box[4]) * scale / 2.0))


def proposal_features(candidate_points, box, initial_score, ground_xyz,
                      road_local_radius=5.0, road_tree=None,
                      global_road_model=None):
    inside = scaled_box_mask(candidate_points[:, :3], box, 1.2)
    points = candidate_points[inside]
    vp_mask, lidar_mask = source_masks(points)
    vp = np.asarray(points[vp_mask, :3], dtype=np.float64)
    lidar = np.asarray(points[lidar_mask, :3], dtype=np.float64)
    road = np.asarray(ground_xyz, dtype=np.float64)
    if road_tree is not None and len(road):
        footprint_radius = 0.6 * float(np.hypot(box[3], box[4]))
        local_indices = road_tree.query_ball_point(
            box[:2], max(road_local_radius, footprint_radius))
        local_road = road[np.asarray(local_indices, dtype=np.int64)]
        nearest = float(road_tree.query(box[:2], k=1)[0])
    else:
        local_road = road
        nearest = (float(np.min(np.linalg.norm(road[:, :2] - box[:2], axis=1)))
                   if len(road) else float('nan'))
    global_coefficients = (global_road_model['coefficients']
                           if global_road_model is not None else None)
    global_rmse = (global_road_model['rmse']
                   if global_road_model is not None else float('nan'))
    model = fit_road_model(
        local_road, box[:2], radius=road_local_radius,
        global_coefficients=global_coefficients, global_rmse=global_rmse)

    values = {
        'initial_score': float(initial_score),
        'box_x': float(box[0]), 'box_y': float(box[1]),
        'box_z': float(box[2]), 'box_l': float(box[3]),
        'box_w': float(box[4]), 'box_h': float(box[5]),
        'box_yaw': float(box[6]),
        'log1p_vp_count': float(np.log1p(len(vp))),
        'log1p_lidar_count': float(np.log1p(len(lidar))),
    }
    for prefix, xyz in (('vp', vp), ('lidar', lidar)):
        for percentile, value in zip(PERCENTILES, percentiles(xyz[:, 2])):
            values['%s_raw_z_p%d' % (prefix, percentile)] = value
        for index, value in enumerate(edge_histogram(xyz[:, 2], RAW_Z_EDGES)):
            values['%s_raw_z_bin_%d' % (prefix, index)] = value

    if model is None:
        vp_height = np.full(len(vp), np.nan)
        lidar_height = np.full(len(lidar), np.nan)
        road_values = [float('nan')] * 9
    else:
        coefficients = model['coefficients']
        vp_height = road_height(vp, coefficients)
        lidar_height = road_height(lidar, coefficients)
        bottom = np.asarray([[box[0], box[1], box[2] - box[5] / 2.0]])
        bottom_height = float(road_height(bottom, coefficients)[0])
        footprint = footprint_mask(local_road[:, :2], box)
        footprint_count = int(footprint.sum())
        area = max(float(box[3] * box[4] * 1.2 * 1.2), 1e-6)
        road_values = [
            bottom_height, float(coefficients[0]), float(coefficients[1]),
            float(np.log1p(footprint_count)), footprint_count / area,
            nearest, float(np.log1p(model['local_count'])), model['rmse'],
            float(model['used_local']),
        ]
    for prefix, heights in (('vp', vp_height), ('lidar', lidar_height)):
        finite = heights[np.isfinite(heights)]
        for percentile, value in zip(PERCENTILES, percentiles(finite)):
            values['%s_road_h_p%d' % (prefix, percentile)] = value
        for index, value in enumerate(interval_ratios(finite, HEIGHT_BINS)):
            values['%s_road_h_bin_%d' % (prefix, index)] = value
    for name, value in zip(ROAD_FEATURES[-9:], road_values):
        values[name] = value
    vector = np.asarray([values[name] for name in FEATURE_NAMES], dtype=np.float32)
    return vector, len(vp), len(lidar)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proposal_npz', type=Path, required=True)
    parser.add_argument('--kitti_root', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--plane_source', choices=('auto', 'file', 'lidar_ransac'),
                        default='lidar_ransac')
    parser.add_argument('--ransac_iterations', type=int, default=96)
    parser.add_argument('--ransac_seed', type=int, default=20260925)
    parser.add_argument('--road_inlier_threshold', type=float, default=0.15)
    parser.add_argument('--road_local_radius', type=float, default=5.0)
    parser.add_argument('--max_frames', type=int, default=None)
    parser.add_argument('--validate_only', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    proposal_path = args.proposal_npz.resolve()
    export = load_label_blind_export(proposal_path)
    with np.load(proposal_path, allow_pickle=False) as data:
        if 'proposal_scores' not in data.files:
            raise KeyError('proposal export misses proposal_scores')
        scores = data['proposal_scores']
    if scores.shape != export['valid'].shape:
        raise ValueError('proposal_scores shape does not match valid')
    base = args.kitti_root.resolve() / 'training'
    if args.validate_only:
        result = {
            'status': ('ready' if (base / 'velodyne_depth').is_dir()
                       and (base / 'calib').is_dir() else 'missing_required_inputs'),
            'proposal_shape': list(export['valid'].shape),
            'valid_proposal_count': int(export['valid'].sum()),
            'kitti_training_root': str(base),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    from scipy.spatial import cKDTree
    from pcdet.utils.calibration_kitti import Calibration

    shape = export['valid'].shape
    features = np.full(shape + (len(FEATURE_NAMES),), np.nan, dtype=np.float32)
    vp_count = np.full(shape, -1, dtype=np.int32)
    lidar_count = np.full(shape, -1, dtype=np.int32)
    processed = np.zeros(shape[0], dtype=bool)
    failures, plane_sources = [], {}
    frame_limit = shape[0] if args.max_frames is None else min(shape[0], args.max_frames)
    for frame_index in range(frame_limit):
        if frame_index % 100 == 0:
            print('[VP-GP-P1 export] frame %d/%d' % (frame_index, frame_limit),
                  flush=True)
        frame_id = str(export['frame_id'][frame_index])
        point_path = base / 'velodyne_depth' / (frame_id + '.npy')
        calib_path = base / 'calib' / (frame_id + '.txt')
        plane_path = base / 'planes' / (frame_id + '.txt')
        if not point_path.is_file() or not calib_path.is_file():
            failures.append({'frame_id': frame_id, 'reason': 'missing points or calibration'})
            continue
        try:
            points = np.load(point_path, allow_pickle=False).astype(np.float32, copy=False)
            source_masks(points)
            calibration = Calibration(calib_path)
            _, road_context, plane_source = resolve_road_plane(
                points, calibration, plane_path, args.plane_source,
                np.random.RandomState(args.ransac_seed + int(frame_id)),
                ransac_iterations=args.ransac_iterations,
                inlier_threshold=args.road_inlier_threshold)
            plane_sources[plane_source] = plane_sources.get(plane_source, 0) + 1
            tree = cKDTree(points[:, :2])
            ground = road_context['ground_xyz']
            road_tree = cKDTree(ground[:, :2]) if len(ground) else None
            global_road_model = fit_road_model(
                ground, [0.0, 0.0], radius=0.0, min_points=len(ground) + 1)
            for proposal_index in np.flatnonzero(export['valid'][frame_index]):
                box = export['initial_rois'][frame_index, proposal_index]
                radius = 0.6 * float(np.hypot(box[3], box[4]))
                candidate = np.asarray(tree.query_ball_point(box[:2], radius), dtype=np.int64)
                vector, vp_n, lidar_n = proposal_features(
                    points[candidate], box,
                    scores[frame_index, proposal_index],
                    ground, road_local_radius=args.road_local_radius,
                    road_tree=road_tree, global_road_model=global_road_model)
                features[frame_index, proposal_index] = vector
                vp_count[frame_index, proposal_index] = vp_n
                lidar_count[frame_index, proposal_index] = lidar_n
            processed[frame_index] = True
        except Exception as error:
            failures.append({'frame_id': frame_id, 'reason': str(error)})

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    sidecar = output_dir / 'road_relative_sparse_features_p1.npz'
    np.savez_compressed(
        sidecar, frame_id=export['frame_id'], valid=export['valid'],
        processed_frame=processed, features=features,
        feature_names=np.asarray(FEATURE_NAMES), vp_count=vp_count,
        lidar_count=lidar_count,
        proposal_npz_sha256=np.asarray(sha256_file(proposal_path)),
        point_selection_scale=np.asarray(1.2, dtype=np.float32))
    summary = {
        'status': ('complete' if int(processed.sum()) == shape[0] and not failures
                   else 'partial'),
        'experiment': 'VP-GP-P1 feature export',
        'scope': 'all valid proposals; label blind; exact 1.2x initial box',
        'proposal_npz': str(proposal_path),
        'proposal_npz_sha256': sha256_file(proposal_path),
        'sidecar_sha256': sha256_file(sidecar),
        'frame_count': int(shape[0]),
        'processed_frame_count': int(processed.sum()),
        'valid_proposal_count': int(export['valid'].sum()),
        'feature_names': list(FEATURE_NAMES),
        'plane_source_counts': plane_sources,
        'failed_frame_count': len(failures),
        'failed_frames_first_20': failures[:20],
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
