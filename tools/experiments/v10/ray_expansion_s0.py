"""S0-P group geometry and center-preserving side voxel budget (no training)."""

import ast
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RANGE_NAMES = ('0_20', '20_40', '40_60', '60_plus')


def load_calibration_class():
    """Execute the project's CPU calibration code, without importing torch.

    CPU methods are unchanged. CUDA methods still require torch and are unused.
    """
    path = ROOT / 'pcdet/utils/calibration_kitti.py'
    module = ast.parse(path.read_text(encoding='utf-8'))
    module.body = [node for node in module.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    namespace = {'np': np, 're': re}
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    return namespace['Calibration']


def range_bin(distance):
    return np.searchsorted([20., 40., 60.], distance, side='right').astype(np.int8)


def make_groups(points, calib, radius, source_ids=None, min_depth=0., max_depth=np.inf):
    """Keep centers bitwise; side radii act on camera-z, not Euclidean range.

    Raw .npy has no uv metadata. Recover continuous uv/camera-z through the
    project's projection API; never round to a pixel or rebuild the center.
    """
    points = np.asarray(points, dtype=np.float32)
    radius = np.broadcast_to(np.asarray(radius, dtype=np.float64), (len(points),))
    if not np.isfinite(points).all() or not np.isfinite(radius).all() or (radius < 0).any():
        raise ValueError('nonfinite points or invalid radius')
    uv, depth = calib.lidar_to_img(points[:, :3])
    if not np.isfinite(uv).all() or not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError('source VP must have finite positive projected camera-z')
    group = np.repeat(points[:, None, :], 3, axis=1)
    valid = np.ones((len(points), 3), dtype=bool)
    for h, sign in ((1, -1.), (2, 1.)):
        side_z = depth + sign * radius
        valid[:, h] = (side_z > min_depth) & (side_z <= max_depth)
        safe_z = np.where(valid[:, h], side_z, depth)
        xyz = calib.rect_to_lidar(calib.img_to_rect(uv[:, 0], uv[:, 1], safe_z))
        group[:, h, :3] = xyz.astype(np.float32)
        # Zero means exactly coincident, including voxel-edge roundoff cases.
        group[radius == 0, h, :3] = points[radius == 0, :3]
    return {'points': group, 'depth_valid': valid,
            'source_vp_id': np.arange(len(points)) if source_ids is None else np.asarray(source_ids),
            'hypothesis_type': np.tile(np.array([0, 1, 2], dtype=np.int8), (len(points), 1)),
            'source_distance_bin': range_bin(np.linalg.norm(points[:, :3], axis=1)),
            'radius_camera_z_m': radius, 'raw_uv': uv, 'raw_camera_z': depth}


def select_groups(groups, indices):
    return {key: value[indices].copy() for key, value in groups.items()}


def transform_groups(groups, matrix):
    """Shared affine simulation only; actual validation uses project X_TRANS."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError('expected affine 4x4 matrix')
    result = {key: value.copy() for key, value in groups.items()}
    result['points'][:, :, :3] = np.dot(groups['points'][:, :, :3], matrix[:3, :3].T) + matrix[:3, 3]
    return result


def geometry_diagnostic(groups, calib, max_samples=1000):
    n = len(groups['points'])
    index = np.linspace(0, n - 1, min(n, max_samples)).astype(int) if n else np.array([], dtype=int)
    if not n:
        return {'num_checked': 0}
    xyz = groups['points'][index, :, :3].astype(np.float64)
    uv, z = groups['raw_uv'][index], groups['raw_camera_z'][index]
    rebuilt = calib.rect_to_lidar(calib.img_to_rect(uv[:, 0], uv[:, 1], z))
    delta = np.linalg.norm(rebuilt - xyz[:, 0], axis=1)
    positive = (groups['radius_camera_z_m'][index] > 0) & groups['depth_valid'][index, 1:].all(axis=1)
    a, b = xyz[:, 0] - xyz[:, 1], xyz[:, 2] - xyz[:, 0]
    sine = np.linalg.norm(np.cross(a, b), axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
    ordered = np.sum(a * b, axis=1) > 0
    projected_z = [calib.lidar_to_img(xyz[:, h])[1] for h in (0, 1, 2)]
    expected = groups['radius_camera_z_m'][index]
    z_error = np.maximum(np.abs(projected_z[1] - (z - expected)), np.abs(projected_z[2] - (z + expected)))
    valid = groups['depth_valid'][index, 1:].all(axis=1)
    return {'num_checked': len(index), 'num_positive_valid_rays': int(positive.sum()),
            'reconstruction_xyz_error_max_m': float(delta.max()),
            'reconstruction_xyz_error_p95_m': float(np.percentile(delta, 95)),
            'ray_sine_max': float(sine[positive].max()) if positive.any() else 0.,
            'ray_ordered': bool(ordered[positive].all()),
            'camera_z_offset_error_max_m': float(z_error[valid].max()) if valid.any() else 0.}


def voxel_mapping(points, voxel_size, limits):
    """Map in float32 like Point2VoxelCPU; zyx coordinates, exclusive upper."""
    xyz = np.asarray(points[:, :3], dtype=np.float32)
    lower, upper = np.asarray(limits[:3], np.float32), np.asarray(limits[3:], np.float32)
    size = np.asarray(voxel_size, np.float32)
    grid = np.round((upper - lower) / size).astype(np.int64)
    ijk = np.floor((xyz - lower) / size).astype(np.int64)
    inside = np.isfinite(xyz).all(axis=1) & (xyz >= lower).all(axis=1) & (xyz < upper).all(axis=1)
    inside &= (ijk >= 0).all(axis=1) & (ijk < grid).all(axis=1)
    return ijk[:, ::-1].astype(np.int32), inside


def coord_keys(coords, voxel_size, limits):
    grid = np.round((np.asarray(limits[3:], np.float32) - np.asarray(limits[:3], np.float32)) /
                    np.asarray(voxel_size, np.float32)).astype(np.int64)
    coords = np.asarray(coords, dtype=np.int64)
    return (coords[:, 0] * grid[1] + coords[:, 1]) * grid[0] + coords[:, 2]


def identity(a, b):
    return {key + '_equal': bool(np.array_equal(a[key], b[key])) for key in ('coords', 'voxels', 'num_points')}


def mean_features(voxels, num_points):
    return voxels.sum(axis=1) / np.maximum(num_points[:, None], 1)


def validate_identity(a, b):
    result = identity(a, b)
    result['features_equal'] = bool(np.array_equal(mean_features(a['voxels'], a['num_points']),
                                                   mean_features(b['voxels'], b['num_points'])))
    if not all(result.values()):
        raise AssertionError('baseline identity failed: ' + str(result))
    return result


def proportional_capacity(budgets, capacity):
    budgets = np.asarray(budgets, dtype=np.int64)
    if budgets.sum() <= capacity:
        return budgets.copy()
    if capacity <= 0:
        return np.zeros_like(budgets)
    shares = capacity * budgets.astype(float) / budgets.sum()
    quotas = np.floor(shares).astype(np.int64)
    order = np.lexsort((np.arange(len(budgets)), -(shares - quotas)))
    quotas[order[:capacity - int(quotas.sum())]] += 1
    return quotas


def add_side_voxels(baseline, groups, voxel_size, limits, beta=.5, hard_max=40000, audit=True):
    """Append new voxels; never mutate any baseline tensor or coordinate.

    Center ownership uses source-bin support among stored point slots, ties
    choosing smaller bin. Sides in truncated-away center voxels are ineligible.
    """
    if not 0 <= beta <= .5 or hard_max < len(baseline['coords']):
        raise ValueError('beta must be in [0,.5]; hard max cannot discard baseline')
    points = groups['points']
    center_coords, inside = voxel_mapping(points[:, 0], voxel_size, limits)
    center_keys = coord_keys(center_coords, voxel_size, limits)
    base_keys = coord_keys(baseline['coords'], voxel_size, limits)
    order = np.argsort(base_keys)
    sorted_keys = base_keys[order]
    location = np.searchsorted(sorted_keys, center_keys)
    match = location < len(sorted_keys)
    if len(sorted_keys):
        match &= sorted_keys[np.minimum(location, len(sorted_keys) - 1)] == center_keys
    eligible = inside & match
    owner_counts = np.zeros((len(base_keys), 4), dtype=np.int64)
    # Recover the source bin for retained center tensor slots in original input
    # order. The voxel backend must be first-arrival / first max_points.
    ids = np.flatnonzero(eligible)
    base_index = order[location[ids]] if len(ids) else np.array([], dtype=int)
    grouped_order = np.argsort(base_index, kind='mergesort')
    sorted_index = base_index[grouped_order]
    first = np.r_[0, np.flatnonzero(np.diff(sorted_index)) + 1] if len(sorted_index) else np.array([], dtype=int)
    rank = np.arange(len(sorted_index)) - np.repeat(first, np.diff(np.r_[first, len(sorted_index)])) if len(sorted_index) else np.array([], dtype=int)
    slots = rank < baseline['num_points'][sorted_index]
    kept_source = ids[grouped_order][slots]
    np.add.at(owner_counts, (sorted_index[slots], groups['source_distance_bin'][kept_source]), 1)
    if len(base_keys) and (owner_counts.sum(axis=1) != baseline['num_points']).any():
        raise AssertionError('cannot recover every original center voxel point slot')
    # Verify coordinate mapping and slot ordering against actual backend tensors.
    if audit and len(kept_source):
        actual = baseline['voxels'][sorted_index[slots], rank[slots]]
        if not np.array_equal(actual, points[kept_source, 0]):
            raise AssertionError('voxel mapping / first-arrival slots differ from project voxel backend')
    owners = np.argmax(owner_counts, axis=1) if len(base_keys) else np.array([], dtype=int)
    center_counts = np.bincount(owners, minlength=4)
    budgets = np.floor(beta * center_counts).astype(int)
    quotas = proportional_capacity(budgets, max(0, hard_max - len(base_keys)))

    side = points[:, 1:].reshape(-1, points.shape[-1])
    side_bins = np.repeat(groups['source_distance_bin'], 2)
    side_ids = np.repeat(groups['source_vp_id'], 2) if audit else None
    side_types = np.tile(np.array([1, 2], dtype=np.int8), len(points)) if audit else None
    depth_valid = groups['depth_valid'][:, 1:].reshape(-1)
    side_coords, side_inside = voxel_mapping(side, voxel_size, limits)
    valid = depth_valid & side_inside & np.repeat(eligible, 2)
    selected = np.flatnonzero(valid)
    keys = coord_keys(side_coords[selected], voxel_size, limits)
    unique, inverse = np.unique(keys, return_inverse=True)
    count = np.bincount(inverse, minlength=len(unique))
    support_by_bin = np.zeros((len(unique), 4), dtype=np.int64)
    np.add.at(support_by_bin, (inverse, side_bins[selected]), 1)
    new_owner = np.argmax(support_by_bin, axis=1) if len(unique) else np.array([], dtype=int)
    overlap = np.in1d(unique, base_keys)
    new = ~overlap
    budget_keep, hardware_keep = [], []
    per_range = []
    for b in range(4):
        candidate = np.flatnonzero(new & (new_owner == b))
        # Support descending, coordinate linear index ascending is a fixed tie.
        ranked = candidate[np.lexsort((unique[candidate], -count[candidate]))]
        if audit:
            budget_keep.extend(ranked[:budgets[b]])
        hardware_keep.extend(ranked[:min(budgets[b], quotas[b])])
        if audit:
            candidate_count = len(candidate)
            overlap_count = int(np.count_nonzero(overlap & (new_owner == b)))
            per_range.append({'range': RANGE_NAMES[b], 'center_voxels': int(center_counts[b]),
                          'side_candidates': int(np.count_nonzero(valid & (side_bins == b))),
                          'raw_side_voxels': int(np.count_nonzero(new_owner == b)),
                          'unique_new_side_voxels': candidate_count, 'side_overlap_center': overlap_count,
                          'budget': int(budgets[b]), 'hardware_quota': int(quotas[b]),
                          'budget_kept': min(candidate_count, int(budgets[b])),
                          'hardware_kept': min(candidate_count, int(quotas[b])),
                          'budget_saturated': bool(candidate_count > budgets[b])})
    kept = np.asarray(hardware_keep, dtype=int)
    max_points = baseline['voxels'].shape[1]
    voxels = np.zeros((len(kept), max_points, points.shape[-1]), dtype=baseline['voxels'].dtype)
    coords = np.zeros((len(kept), 3), dtype=baseline['coords'].dtype)
    nums = np.zeros(len(kept), dtype=baseline['num_points'].dtype)
    slot_group = np.argsort(inverse, kind='mergesort')
    starts = np.r_[0, np.cumsum(count)]
    saved_ids = np.full((len(kept), max_points), -1, dtype=np.int64) if audit else None
    saved_types = np.zeros((len(kept), max_points), dtype=np.int8) if audit else None
    overflow = 0
    for i, j in enumerate(kept):
        contribution = selected[slot_group[starts[j]:starts[j+1]]]
        chosen = contribution[:max_points]
        nums[i] = len(chosen)
        voxels[i, :len(chosen)] = side[chosen]
        coords[i] = side_coords[chosen[0]]
        if audit:
            saved_ids[i, :len(chosen)] = side_ids[chosen]
            saved_types[i, :len(chosen)] = side_types[chosen]
        overflow += max(0, len(contribution) - max_points)
    result = {'coords': np.concatenate([baseline['coords'], coords]),
              'voxels': np.concatenate([baseline['voxels'], voxels]),
              'num_points': np.concatenate([baseline['num_points'], nums])}
    if not audit:
        return result, {}, [], {}
    core = {key: value[:len(base_keys)] for key, value in result.items()}
    validate_identity(baseline, core)
    if len(result['coords']) > hard_max or len(np.unique(coord_keys(result['coords'], voxel_size, limits))) != len(result['coords']):
        raise AssertionError('capacity or uniqueness violated')
    nvalid = int(valid.sum())
    stats = {'num_source_vp': len(points), 'num_center_points': int(inside.sum()),
             'num_raw_center_voxels': int(len(np.unique(center_keys[inside]))),
             'num_center_voxel_cap_dropped': int(len(np.unique(center_keys[inside])) - len(base_keys)),
             'num_center_cap_excluded_groups': int(np.count_nonzero(inside & ~eligible)),
             'num_valid_side_minus': int(valid.reshape(-1, 2)[:, 0].sum()),
             'num_valid_side_plus': int(valid.reshape(-1, 2)[:, 1].sum()),
             'num_side_invalid_depth': int((~depth_valid).sum()),
             'num_side_out_of_range': int(np.count_nonzero(depth_valid & ~side_inside)),
             'num_side_center_ineligible': int(np.count_nonzero(depth_valid & side_inside & ~np.repeat(eligible, 2))),
             'num_center_voxels': len(base_keys), 'num_raw_side_voxels': len(unique),
             'num_side_overlap_center_voxels': int(overlap.sum()), 'num_unique_new_side_voxels': int(new.sum()),
             'num_budget_kept_side_voxels': len(budget_keep), 'num_hardware_kept_side_voxels': len(kept),
             'final_num_voxels': len(result['coords']), 'side_budget_saturated': bool(new.sum() > len(budget_keep)),
             'side_hardware_limited': bool(len(kept) < len(budget_keep)), 'side_point_overflow_count': overflow,
             'side_point_overflow_all_candidates': int(np.maximum(count[new] - max_points, 0).sum()),
             'num_stored_side_points': int(nums.sum()),
             'valid_side_ratio': nvalid / float(2 * len(points)) if len(points) else None,
             'overlap_ratio': int(overlap.sum()) / float(len(unique)) if len(unique) else None,
             'unique_expansion_efficiency': int(new.sum()) / float(len(unique)) if len(unique) else None,
             'budget_keep_ratio': len(budget_keep) / float(new.sum()) if new.any() else None,
             'hardware_keep_ratio': len(kept) / float(new.sum()) if new.any() else None,
             'growth': len(kept) / float(len(base_keys)) if len(base_keys) else None}
    return result, stats, per_range, {'source_vp_id': saved_ids, 'hypothesis_type': saved_types,
                                     'source_distance_bin': new_owner[kept]}


def numpy_voxelize_test_only(points, voxel_size, limits, max_points=5, max_voxels=40000):
    """Small independent reference for CPU unit tests; never a server fallback."""
    coords, inside = voxel_mapping(points, voxel_size, limits)
    storage, order = {}, []
    for point, coord in zip(points[inside], coords[inside]):
        key = tuple(coord)
        if key not in storage:
            if len(order) >= max_voxels:
                continue
            storage[key] = []
            order.append(key)
        if len(storage[key]) < max_points:
            storage[key].append(point.copy())
    voxels = np.zeros((len(order), max_points, points.shape[1]), dtype=np.float32)
    nums = np.zeros(len(order), dtype=np.int32)
    for i, key in enumerate(order):
        nums[i] = len(storage[key])
        voxels[i, :nums[i]] = storage[key]
    return {'voxels': voxels, 'coords': np.asarray(order, dtype=np.int32).reshape(-1, 3), 'num_points': nums}
