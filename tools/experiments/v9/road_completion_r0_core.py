"""Shared NumPy geometry for the R0 road-completion experiments."""

import math
from pathlib import Path

import numpy as np


METHODS = ('sparse_fit', 'neighbor', 'similarity_guided')


def fit_height_plane(points_xyz):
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
    return {
        'height_mae_m': mae,
        'angle_error_deg': angle_error_degrees(predicted, truth),
        'failed': bool(mae > failure_threshold), 'valid': True,
    }


def similarity_weight(sparse_model, neighbor_model, bounds,
                      angle_scale_deg=5.0, height_scale_m=0.20,
                      rmse_scale_m=0.10, max_angle_deg=15.0,
                      max_boundary_gap_m=0.50):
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
                          regularization=2.0):
    weight, diagnostics = similarity_weight(sparse_model, neighbor_model, bounds)
    diagnostics['similarity_weight'] = weight
    if sparse_model is None:
        return None, diagnostics
    if neighbor_model is None or weight <= 0.0 or regularization <= 0.0:
        return sparse_model, diagnostics
    points = np.asarray(sparse_points, dtype=np.float64)
    data_design = np.column_stack((points[:, 0], points[:, 1], np.ones(len(points))))
    anchors = evaluation_grid(bounds, steps_x=3, steps_y=3)
    prior_design = np.column_stack((anchors, np.ones(len(anchors))))
    data_scale = 1.0 / math.sqrt(len(points))
    prior_scale = math.sqrt(regularization * weight / len(anchors))
    design = np.vstack((data_design * data_scale, prior_design * prior_scale))
    target = np.r_[points[:, 2] * data_scale,
                   plane_heights(neighbor_model['coefficients'], anchors) * prior_scale]
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    residual = points[:, 2] - plane_heights(coefficients, points[:, :2])
    return {
        'coefficients': coefficients,
        'rmse': float(np.sqrt(np.mean(residual ** 2))),
        'count': int(len(points)),
    }, diagnostics


def reliability_first_guided_fit(sparse_points, sparse_model, neighbor_model,
                                 predecessor_model, target_bounds,
                                 neighbor_bounds, regularization=2.0,
                                 extreme_sparse_max_points=3):
    """R0.5 safeguard: an unreliable target plane cannot veto source continuity.

    For more than three observations this is exactly ``similarity_guided_fit``.
    At three or fewer points, continuity is judged only between two reliable
    source patches.  A continuous source chain propagates the nearest source
    plane; absent or discontinuous source evidence falls back to Sparse Fit.
    """
    points = np.asarray(sparse_points, dtype=np.float64)
    if len(points) > extreme_sparse_max_points:
        model, diagnostics = similarity_guided_fit(
            points, sparse_model, neighbor_model, target_bounds,
            regularization=regularization)
        diagnostics.update({
            'safeguard_applied': False,
            'guidance_source': 'target_similarity',
            'source_continuity_weight': float('nan'),
            'source_continuity_angle_deg': float('nan'),
            'source_boundary_gap_m': float('nan'),
        })
        return model, diagnostics

    # Retain target diagnostics for failure analysis, but never use them as a
    # veto when the target has only three observations.
    _, target_diagnostics = similarity_weight(
        sparse_model, neighbor_model, target_bounds)
    source_weight, source_diagnostics = similarity_weight(
        neighbor_model, predecessor_model, neighbor_bounds)
    diagnostics = {
        'similarity_weight': source_weight,
        'angle_deg': target_diagnostics['angle_deg'],
        'boundary_gap_m': target_diagnostics['boundary_gap_m'],
        'safeguard_applied': True,
        'source_continuity_weight': source_weight,
        'source_continuity_angle_deg': source_diagnostics['angle_deg'],
        'source_boundary_gap_m': source_diagnostics['boundary_gap_m'],
    }
    if neighbor_model is not None and predecessor_model is not None and source_weight > 0.0:
        diagnostics['guidance_source'] = 'source_continuity_neighbor'
        return {
            'coefficients': np.asarray(neighbor_model['coefficients']).copy(),
            'rmse': float(neighbor_model['rmse']),
            'count': int(neighbor_model['count']),
        }, diagnostics
    diagnostics['guidance_source'] = 'source_continuity_rejected_sparse_fallback'
    return sparse_model, diagnostics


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
    points = np.asarray(points_xyz, dtype=np.float64)
    keep = np.zeros(len(points), dtype=bool)
    for key in np.unique(patch_ids[valid], axis=0):
        mask = valid & (patch_ids[:, 0] == key[0]) & (patch_ids[:, 1] == key[1])
        local = points[mask]
        if len(local):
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
    for key_array in np.unique(ids[valid], axis=0):
        key = (int(key_array[0]), int(key_array[1]))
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


def frame_paths(velodyne_dir, split_file=None, max_frames=100):
    velodyne_dir = Path(velodyne_dir)
    if split_file:
        ids = [line.strip() for line in split_file.read_text(encoding='utf-8').splitlines()
               if line.strip()]
        paths = [velodyne_dir / (frame_id + '.bin') for frame_id in ids]
        paths = [path for path in paths if path.is_file()]
    else:
        paths = sorted(velodyne_dir.glob('*.bin'))
    return paths[:max_frames] if max_frames is not None else paths
