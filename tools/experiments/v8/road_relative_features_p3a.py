"""Road-relative point features for the VP-GP-P3A network experiment.

This module is deliberately NumPy-only so the geometry can be unit-tested
without importing CUDA/spconv.  XYZ is never changed; five feature channels
are appended to the original point array.
"""

import math

import numpy as np


ROAD_FEATURE_NAMES = (
    'road_height_m', 'road_slope_x', 'road_slope_y',
    'road_quality', 'distance_xy_m',
)


def _fit_height_plane(points_xyz):
    """Return z=ax+by+c coefficients and vertical RMSE."""
    points = np.asarray(points_xyz, dtype=np.float64)
    design = np.column_stack((points[:, 0], points[:, 1], np.ones(len(points))))
    coefficients = np.linalg.lstsq(design, points[:, 2], rcond=None)[0]
    residual = points[:, 2] - design.dot(coefficients)
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    return coefficients, rmse


def fit_ground_inliers(lidar_points, rng_seed=20260927, iterations=64,
                       inlier_threshold=0.15, max_tilt_degrees=20.0,
                       max_fit_points=4000, forward_range=(0.0, 70.4),
                       lateral_limit=40.0, z_range=(-3.2, -0.6)):
    """Deterministically find road inliers from real LiDAR in LiDAR space."""
    points = np.asarray(lidar_points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError('lidar_points must have shape (N, >=3)')
    xyz = points[:, :3]
    candidate_mask = (
        np.isfinite(xyz).all(axis=1)
        & (xyz[:, 0] >= forward_range[0])
        & (xyz[:, 0] <= forward_range[1])
        & (np.abs(xyz[:, 1]) <= lateral_limit)
        & (xyz[:, 2] >= z_range[0])
        & (xyz[:, 2] <= z_range[1])
    )
    candidates = xyz[candidate_mask]
    if len(candidates) < 3:
        return None, np.empty((0, 3), dtype=np.float32)
    rng = np.random.RandomState(int(rng_seed))
    if len(candidates) > max_fit_points:
        fit = candidates[rng.choice(len(candidates), max_fit_points, replace=False)]
    else:
        fit = candidates
    max_slope = math.tan(math.radians(max_tilt_degrees))
    best_mask, best_median = None, float('inf')
    for _ in range(int(iterations)):
        sample = fit[rng.choice(len(fit), 3, replace=False)]
        try:
            coefficients, _ = _fit_height_plane(sample)
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(coefficients).all() or np.linalg.norm(coefficients[:2]) > max_slope:
            continue
        residual = np.abs(
            fit[:, 2] - coefficients[0] * fit[:, 0]
            - coefficients[1] * fit[:, 1] - coefficients[2])
        inliers = residual <= inlier_threshold
        count = int(inliers.sum())
        median = float(np.median(residual[inliers])) if count else float('inf')
        if (best_mask is None or count > int(best_mask.sum())
                or (count == int(best_mask.sum()) and median < best_median)):
            best_mask, best_median = inliers, median
    if best_mask is None or int(best_mask.sum()) < 3:
        return None, np.empty((0, 3), dtype=np.float32)
    coefficients, rmse = _fit_height_plane(fit[best_mask])
    if np.linalg.norm(coefficients[:2]) > max_slope:
        return None, np.empty((0, 3), dtype=np.float32)
    residual = np.abs(
        candidates[:, 2] - coefficients[0] * candidates[:, 0]
        - coefficients[1] * candidates[:, 1] - coefficients[2])
    ground = candidates[residual <= inlier_threshold]
    model = {'coefficients': coefficients, 'rmse': rmse, 'count': int(len(ground))}
    return model, ground.astype(np.float32, copy=False)


def road_features(points_xyz, global_model, ground_xyz, local_radius=5.0,
                  local_min_points=6, quality_count=32,
                  quality_rmse_scale=0.15, height_clip=(-3.0, 5.0),
                  max_tilt_degrees=20.0):
    """Compute [height, slope_x, slope_y, quality, distance] per point.

    A local plane is shared by all points in one ``local_radius`` XY cell and
    is fit from global road inliers inside a circle of that radius.  Cells with
    insufficient support use the global plane with quality zero.
    """
    xyz = np.asarray(points_xyz, dtype=np.float64)
    output = np.zeros((len(xyz), len(ROAD_FEATURE_NAMES)), dtype=np.float32)
    if not len(xyz):
        return output
    output[:, 4] = np.linalg.norm(xyz[:, :2], axis=1).astype(np.float32)
    if global_model is None:
        return output
    ground = np.asarray(ground_xyz, dtype=np.float64)
    global_coefficients = np.asarray(global_model['coefficients'], dtype=np.float64)
    cell_size = float(local_radius)
    cell_ids = np.floor(xyz[:, :2] / cell_size).astype(np.int64)
    unique_cells, inverse = np.unique(cell_ids, axis=0, return_inverse=True)
    max_slope = math.tan(math.radians(max_tilt_degrees))
    for cell_index, cell in enumerate(unique_cells):
        point_mask = inverse == cell_index
        center = (cell.astype(np.float64) + 0.5) * cell_size
        coefficients = global_coefficients
        quality = 0.0
        if len(ground):
            distance = np.linalg.norm(ground[:, :2] - center, axis=1)
            local = ground[distance <= local_radius]
            if len(local) >= int(local_min_points):
                try:
                    local_coefficients, rmse = _fit_height_plane(local)
                    if (np.isfinite(local_coefficients).all()
                            and np.linalg.norm(local_coefficients[:2]) <= max_slope):
                        coefficients = local_coefficients
                        support = min(float(len(local)) / float(quality_count), 1.0)
                        quality = support * math.exp(-rmse / quality_rmse_scale)
                except np.linalg.LinAlgError:
                    pass
        selected = xyz[point_mask]
        height = (selected[:, 2] - coefficients[0] * selected[:, 0]
                  - coefficients[1] * selected[:, 1] - coefficients[2])
        output[point_mask, 0] = np.clip(height, height_clip[0], height_clip[1])
        output[point_mask, 1] = coefficients[0]
        output[point_mask, 2] = coefficients[1]
        output[point_mask, 3] = quality
    return output


def append_road_features(lidar_points, virtual_points, mode='VP_ONLY', **kwargs):
    """Append five channels, preserving all original columns exactly."""
    lidar = np.asarray(lidar_points)
    virtual = np.asarray(virtual_points)
    if lidar.ndim != 2 or virtual.ndim != 2 or lidar.shape[1] != virtual.shape[1]:
        raise ValueError('LiDAR and virtual arrays must be 2-D with equal widths')
    if mode not in ('VP_ONLY', 'ALL'):
        raise ValueError('mode must be VP_ONLY or ALL')
    fit_keys = {
        key: kwargs[key] for key in (
            'rng_seed', 'iterations', 'inlier_threshold', 'max_tilt_degrees',
            'max_fit_points', 'forward_range', 'lateral_limit', 'z_range')
        if key in kwargs
    }
    global_model, ground = fit_ground_inliers(lidar, **fit_keys)
    feature_keys = {
        key: kwargs[key] for key in (
            'local_radius', 'local_min_points', 'quality_count',
            'quality_rmse_scale', 'height_clip', 'max_tilt_degrees')
        if key in kwargs
    }
    lidar_extra = (road_features(lidar[:, :3], global_model, ground, **feature_keys)
                   if mode == 'ALL'
                   else np.zeros((len(lidar), 5), dtype=np.float32))
    virtual_extra = road_features(
        virtual[:, :3], global_model, ground, **feature_keys)
    return (
        np.concatenate((lidar.astype(np.float32, copy=False), lidar_extra), axis=1),
        np.concatenate((virtual.astype(np.float32, copy=False), virtual_extra), axis=1),
        {'road_model_valid': global_model is not None, 'ground_count': int(len(ground))},
    )
