"""Offline virtual-point scoring. Python 3.6 / NumPy / SciPy only."""
import numpy as np
from scipy.spatial import cKDTree


def validate_points(points):
    if points.ndim != 2 or points.shape[1] < 4:
        raise ValueError('Expected (N, >=4): XYZ ... source_tag')
    if not np.isfinite(points).all():
        raise ValueError('Non-finite point values')
    if not np.isin(points[:, -1], [1, 2]).all():
        raise ValueError('Last column must be exactly 1 (virtual) or 2 (real)')


def original_bin_budget(x, discard_rate=0.8, bin_num=10, max_distance=60.):
    """Mirror dataset.py partition/input_point_discard counts, including rounding.

    x must be nonnegative (the experiment crops to the detector range first).
    Returns ascending x-bin IDs and quotas; the last bin is unbounded.
    """
    x = np.asarray(x)
    if (not np.isfinite(x).all() or np.any(x < 0) or bin_num < 1 or
            not np.isfinite(max_distance) or max_distance <= 0 or
            not 0 <= discard_rate <= 1):
        raise ValueError('Invalid bin/budget parameters or negative x')
    ids = np.minimum((x / (max_distance / bin_num)).astype(np.int64), bin_num - 1)
    counts = np.bincount(ids, minlength=bin_num)
    if len(x) == 0 or discard_rate == 0:
        return ids, counts
    if discard_rate == 1:
        return ids, np.zeros(bin_num, dtype=np.int64)
    rate = 1. - discard_rate
    position, accumulated, distant = bin_num - 1, 0, 0
    for i in range(bin_num - 1, -1, -1):
        accumulated += int(counts[i])
        if (accumulated + i * counts[i]) / float(len(x)) < rate:
            position, distant = i, accumulated
    quota = int((int(len(x) * rate) - distant) / (position + 0.0001))
    result = counts.copy()
    result[:position] = np.minimum(result[:position], quota)
    return ids, result


def capped_quotas(bin_ids, original, alpha):
    """Cap bins 8/9 in the fixed ten-bin, six-metre experiment protocol."""
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('alpha must be in [0,1]')
    if len(original) != 10:
        raise ValueError('Far cap requires the ten-bin protocol')
    counts = np.bincount(bin_ids, minlength=len(original))
    result = original.copy()
    result[8:] = np.minimum(result[8:], np.floor(alpha * counts[8:]).astype(np.int64))
    return result


def neighbor_counts(query, support, radius, batch_size=256):
    """Exact sphere counts; bounded batches avoid an all-pairs matrix.

    New SciPy uses return_length; old SciPy materializes one query at a time.
    """
    if radius <= 0 or not np.isfinite(radius) or batch_size < 1:
        raise ValueError('radius and batch_size must be positive')
    counts = np.zeros(len(query), dtype=np.int64)
    if not len(query) or not len(support):
        return counts
    tree = cKDTree(support)
    try:
        tree.query_ball_point(query[:1], radius, return_length=True)
        fast = True
    except TypeError:
        fast = False
    if fast:
        for start in range(0, len(query), batch_size):
            counts[start:start + batch_size] = tree.query_ball_point(
                query[start:start + batch_size], radius, return_length=True)
    else:
        for i, point in enumerate(query):
            counts[i] = len(tree.query_ball_point(point, radius))
    return counts


def score_points(virtual, real, radius=0.6, real_weight=3., batch_size=256):
    if real_weight < 0 or not np.isfinite(real_weight):
        raise ValueError('real_weight must be finite and nonnegative')
    nv = neighbor_counts(virtual, virtual, radius, batch_size) - 1
    nl = neighbor_counts(virtual, real, radius, batch_size)
    return nv, nl, nv.astype(np.float64) + real_weight * nl


def select_points(bin_ids, quotas, seed, scores=None, conflict=None):
    """Highest score within each bin; seeded random tie breaks.

    Conflicts are deprioritized, NOT hard deleted: exact quotas take precedence.
    Unknown reference is represented by conflict=False.
    """
    rng = np.random.RandomState(seed)
    keep = np.zeros(len(bin_ids), dtype=np.bool_)
    if scores is not None and (scores.shape != bin_ids.shape or not np.isfinite(scores).all()):
        raise ValueError('Invalid score array')
    if conflict is not None and conflict.shape != bin_ids.shape:
        raise ValueError('Invalid conflict array')
    for b, quota in enumerate(quotas):
        ids = rng.permutation(np.flatnonzero(bin_ids == b))
        if not 0 <= quota <= len(ids):
            raise ValueError('Invalid quota')
        if scores is not None:
            ids = ids[np.argsort(-scores[ids], kind='mergesort')]
        if conflict is not None:
            ids = ids[np.argsort(conflict[ids], kind='mergesort')]
        keep[ids[:quota]] = True
    return keep


def reference_conflicts(path, points, virtual_ids, threshold):
    """Reference NPZ must bind to the complete source array, not a sampled array."""
    if threshold <= 0 or not np.isfinite(threshold):
        raise ValueError('depth threshold must be positive')
    with np.load(str(path), allow_pickle=False) as ref:
        if ref['source_points'].shape != points.shape or not np.array_equal(ref['source_points'], points):
            raise ValueError('Reference source_points does not exactly match input')
        depth, reference, reliable = ref['camera_z'], ref['reference_z'], ref['reliable']
        if any(a.shape != (len(points),) for a in (depth, reference, reliable)):
            raise ValueError('Reference arrays must have one entry per original row')
        if reliable.dtype != np.bool_:
            raise ValueError('reliable must be a boolean array')
        valid = reliable & np.isfinite(depth) & np.isfinite(reference)
        valid[valid] &= (depth[valid] > 0) & (reference[valid] > 0)
        if np.any(reliable & ~valid):
            raise ValueError('Reliable references need finite positive camera-Z values')
        residual = np.full(len(points), np.nan)
        residual[valid] = depth[valid] - reference[valid]
    # Positive-only tests the specific far-side-tail hypothesis.
    conflict = np.zeros(len(points), dtype=np.bool_)
    conflict[valid] = residual[valid] > threshold
    return residual[virtual_ids], conflict[virtual_ids]


def occupied_count(xyz, lower, voxel_size):
    if not len(xyz):
        return 0
    return len(np.unique(np.floor((xyz - lower) / voxel_size).astype(np.int64), axis=0))


def gt_membership(points, label_path, calib_path):
    """Evaluate KITTI boxes directly in rectified camera coordinates; no torch.

    Returns (label row, class, lidar XY range, membership) tuples. GT is never
    used by score_points/select_points.
    """
    calib = {}
    with open(str(calib_path)) as handle:
        for line in handle:
            key, _, value = line.partition(':')
            calib[key] = np.fromstring(value, sep=' ')
    rotation = calib['R0_rect'].reshape(3, 3)
    transform = calib['Tr_velo_to_cam'].reshape(3, 4)
    xyz = np.dot(np.dot(points, transform[:, :3].T) + transform[:, 3], rotation.T)
    combined = np.dot(rotation, transform[:, :3])
    offset = np.dot(rotation, transform[:, 3])
    records = []
    with open(str(label_path)) as handle:
        for row, line in enumerate(handle):
            fields = line.split()
            if not fields or fields[0] == 'DontCare':
                continue
            h, w, length, x, y, z, yaw = map(float, fields[8:15])
            if min(h, w, length) <= 0:
                raise ValueError('Invalid GT dimensions')
            relative = xyz - [x, y, z]
            c, s = np.cos(yaw), np.sin(yaw)
            local_x = c * relative[:, 0] - s * relative[:, 2]
            local_z = s * relative[:, 0] + c * relative[:, 2]
            inside = ((np.abs(local_x) <= length / 2) & (np.abs(local_z) <= w / 2) &
                      (relative[:, 1] >= -h) & (relative[:, 1] <= 0))
            center = np.linalg.solve(combined, np.array([x, y - h / 2, z]) - offset)
            records.append((row, fields[0], float(np.linalg.norm(center[:2])), inside))
    return records
