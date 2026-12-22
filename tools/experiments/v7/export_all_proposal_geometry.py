"""Export pre-Fusion geometry features for every valid inference proposal.

This sidecar is deliberately label-blind: it reads proposal locations and
validity, but never reads matching, GT indices, gains, or route labels.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .screen_road_cues import (
    box_bottom_road_residual,
    heights_above_road,
    points_in_lidar_box,
    resolve_road_plane,
    source_masks,
)


FEATURE_NAMES = (
    'log1p_virtual_count',
    'log1p_lidar_count',
    'virtual_lidar_centroid_xy_gap_m',
    'log1p_road_local_point_count',
    'road_nearest_point_xy_distance_m',
    'virtual_height_p10_m',
    'initial_bottom_abs_road_residual_m',
    'virtual_road_anomaly_ratio',
)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_label_blind_export(path):
    """Materialize only arrays available at inference before refinement."""
    with np.load(path, allow_pickle=False) as data:
        required = ('frame_id', 'valid', 'initial_rois')
        missing = [name for name in required if name not in data.files]
        if missing:
            raise KeyError(f'proposal export misses: {missing}')
        result = {name: data[name] for name in required}
    shape = result['valid'].shape
    if result['initial_rois'].shape != shape + (7,):
        raise ValueError('initial_rois must align with valid proposals')
    if len(result['frame_id']) != shape[0]:
        raise ValueError('frame_id length does not match proposal export')
    return result


def _safe_ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else float('nan')


def proposal_features(candidate_points, candidate_heights, initial_box,
                      calibration, plane, road_context, road_tree,
                      road_local_radius=5.0, xy_margin=0.5, z_margin=0.25,
                      below_tolerance=0.15, contact_height=2.8):
    """Compute causal pre-Fusion features from a spatially pruned point set."""
    inside = points_in_lidar_box(
        candidate_points[:, :3], initial_box, xy_margin, z_margin)
    points = candidate_points[inside]
    heights = candidate_heights[inside]
    virtual_mask, lidar_mask = source_masks(points)
    virtual_count = int(virtual_mask.sum())
    lidar_count = int(lidar_mask.sum())

    centroid_gap = float('nan')
    if virtual_count and lidar_count:
        centroid_gap = float(np.linalg.norm(
            np.median(points[virtual_mask, :2], axis=0)
            - np.median(points[lidar_mask, :2], axis=0)))
    virtual_heights = heights[virtual_mask]
    anomaly = ((virtual_heights < -below_tolerance)
               | (virtual_heights > contact_height))

    ground_xyz = road_context['ground_xyz']
    if road_tree is not None and len(ground_xyz):
        local_indices = road_tree.query_ball_point(
            np.asarray(initial_box[:2]), road_local_radius)
        nearest = float(road_tree.query(
            np.asarray(initial_box[:2]), k=1)[0])
        local_count = int(len(local_indices))
    else:
        nearest, local_count = float('nan'), 0

    values = {
        'log1p_virtual_count': float(np.log1p(virtual_count)),
        'log1p_lidar_count': float(np.log1p(lidar_count)),
        'virtual_lidar_centroid_xy_gap_m': centroid_gap,
        'log1p_road_local_point_count': float(np.log1p(local_count)),
        'road_nearest_point_xy_distance_m': nearest,
        'virtual_height_p10_m': (float(np.percentile(virtual_heights, 10))
                                 if virtual_count else float('nan')),
        'initial_bottom_abs_road_residual_m': abs(box_bottom_road_residual(
            initial_box, calibration, plane)),
        'virtual_road_anomaly_ratio': _safe_ratio(
            int(np.count_nonzero(anomaly)), virtual_count),
    }
    return np.asarray([values[name] for name in FEATURE_NAMES], dtype=np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proposal_npz', type=Path, required=True)
    parser.add_argument('--kitti_root', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--plane_source', choices=('auto', 'file', 'lidar_ransac'),
                        default='lidar_ransac')
    parser.add_argument('--max_frames', type=int, default=None)
    parser.add_argument('--ransac_iterations', type=int, default=96)
    parser.add_argument('--ransac_seed', type=int, default=20260917)
    parser.add_argument('--road_inlier_threshold', type=float, default=0.15)
    parser.add_argument('--road_local_radius', type=float, default=5.0)
    parser.add_argument('--xy_margin', type=float, default=0.5)
    parser.add_argument('--z_margin', type=float, default=0.25)
    return parser.parse_args()


def main():
    args = parse_args()
    from scipy.spatial import cKDTree
    from pcdet.utils.calibration_kitti import Calibration

    proposal_path = args.proposal_npz.resolve()
    export = load_label_blind_export(proposal_path)
    frame_count, proposal_count = export['valid'].shape
    process_count = (frame_count if args.max_frames is None else
                     min(frame_count, args.max_frames))
    features = np.full(
        (frame_count, proposal_count, len(FEATURE_NAMES)),
        np.nan, dtype=np.float32)
    processed = np.zeros(frame_count, dtype=bool)
    failed_frames = []
    plane_sources = {}
    base = args.kitti_root.resolve() / 'training'

    for frame_index in range(process_count):
        frame_id = str(export['frame_id'][frame_index])
        point_path = base / 'velodyne_depth' / f'{frame_id}.npy'
        calib_path = base / 'calib' / f'{frame_id}.txt'
        plane_path = base / 'planes' / f'{frame_id}.txt'
        if not point_path.is_file() or not calib_path.is_file():
            failed_frames.append({'frame_id': frame_id,
                                  'reason': 'missing points or calibration'})
            continue
        try:
            points = np.load(point_path, allow_pickle=False).astype(
                np.float32, copy=False)
            # Fail early if source tags are not exactly the expected real/virtual tags.
            source_masks(points)
            calibration = Calibration(calib_path)
            plane, road_context, resolved_source = resolve_road_plane(
                points, calibration, plane_path, args.plane_source,
                np.random.RandomState(args.ransac_seed + int(frame_id)),
                ransac_iterations=args.ransac_iterations,
                inlier_threshold=args.road_inlier_threshold)
            plane_sources[resolved_source] = plane_sources.get(resolved_source, 0) + 1
            points_rect = calibration.lidar_to_rect(points[:, :3])
            point_heights = heights_above_road(points_rect, plane)
            point_tree = cKDTree(points[:, :2])
            ground_xyz = road_context['ground_xyz']
            road_tree = cKDTree(ground_xyz[:, :2]) if len(ground_xyz) else None
            for proposal_index in np.flatnonzero(export['valid'][frame_index]):
                box = export['initial_rois'][frame_index, proposal_index]
                radius = float(np.hypot(
                    box[3] / 2 + args.xy_margin,
                    box[4] / 2 + args.xy_margin))
                candidate_index = point_tree.query_ball_point(box[:2], radius)
                candidate_index = np.asarray(candidate_index, dtype=np.int64)
                candidate_points = points[candidate_index]
                candidate_heights = point_heights[candidate_index]
                features[frame_index, proposal_index] = proposal_features(
                    candidate_points, candidate_heights, box,
                    calibration, plane, road_context, road_tree,
                    road_local_radius=args.road_local_radius,
                    xy_margin=args.xy_margin, z_margin=args.z_margin)
            processed[frame_index] = True
        except Exception as error:
            failed_frames.append({'frame_id': frame_id, 'reason': str(error)})

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    sidecar_path = output_dir / 'all_proposal_geometry.npz'
    np.savez_compressed(
        sidecar_path,
        frame_id=export['frame_id'],
        valid=export['valid'],
        processed_frame=processed,
        features=features,
        feature_names=np.asarray(FEATURE_NAMES),
        proposal_npz_sha256=np.asarray(sha256_file(proposal_path)),
    )
    finite_rows = np.isfinite(features).all(axis=2) & export['valid']
    summary = {
        'status': ('complete' if process_count == frame_count
                   and not failed_frames else 'partial'),
        'scope': 'all_valid_inference_proposals_label_blind',
        'proposal_npz': str(proposal_path),
        'proposal_npz_sha256': sha256_file(proposal_path),
        'sidecar_sha256': sha256_file(sidecar_path),
        'frame_count': frame_count,
        'processed_frame_count': int(processed.sum()),
        'valid_proposal_count': int(export['valid'].sum()),
        'all_feature_finite_count': int(finite_rows.sum()),
        'feature_names': list(FEATURE_NAMES),
        'plane_source_counts': plane_sources,
        'failed_frame_count': len(failed_frames),
        'failed_frames_first_20': failed_frames[:20],
        'label_blind_inputs': ['frame_id', 'valid', 'initial_rois'],
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
