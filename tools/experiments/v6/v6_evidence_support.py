"""Frozen P2-A support features and replay invariants (NumPy only)."""

import numpy as np

from .v6_xy_predictability import FEATURE_NAMES


SUPPORT_NAMES = ('log1p_n_l', 'log1p_n_v', 'virtual_ratio')
P2_NAMES = FEATURE_NAMES + SUPPORT_NAMES
# Evidence support is joined to the immutable P1 export by the quantities it
# actually depends on.  The later RoI pooling/refinement path contains custom
# CUDA operations that are not repeatable across otherwise identical runs, so
# its boxes and scores are deliberately not part of this sidecar invariant.
SUPPORT_REPLAY_KEYS = (
    'frame_id', 'proposal_id', 'initial_rois', 'valid', 'proposal_scores',
)


def count_points(points, boxes, valid):
    """Count each point in every containing box; boundaries included, z at center."""
    points = np.asarray(points, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('points must be Nx3')
    if boxes.shape != (len(valid), 7) or not np.isfinite(points).all():
        raise ValueError('bad boxes/points')
    if not np.isfinite(boxes[valid]).all() or np.any(boxes[valid, 3:6] <= 0):
        raise ValueError('valid box must be finite with positive dimensions')
    counts = np.zeros(len(boxes), dtype=np.int64)
    for i in np.flatnonzero(valid):
        box = boxes[i]
        delta = points - box[:3]
        # Cheap z/radius filter before the oriented rectangle test.
        radius = np.linalg.norm(box[3:5]) / 2
        mask = ((np.abs(delta[:, 2]) <= box[5] / 2)
                & (np.abs(delta[:, 0]) <= radius)
                & (np.abs(delta[:, 1]) <= radius))
        d = delta[mask]
        c, s = np.cos(box[6]), np.sin(box[6])
        local_x = d[:, 0] * c + d[:, 1] * s
        local_y = -d[:, 0] * s + d[:, 1] * c
        counts[i] = np.count_nonzero(
            (np.abs(local_x) <= box[3] / 2) & (np.abs(local_y) <= box[4] / 2))
    return counts


def support_features(n_l, n_v):
    """Input shape (..., transformations); means are taken before log/ratio."""
    n_l, n_v = np.asarray(n_l), np.asarray(n_v)
    if (n_l.shape != n_v.shape or n_l.ndim < 2 or n_l.shape[-1] == 0
            or not np.isfinite(n_l).all() or not np.isfinite(n_v).all()
            or np.any(n_l < 0) or np.any(n_v < 0)
            or np.any(n_l != np.floor(n_l)) or np.any(n_v != np.floor(n_v))):
        raise ValueError('counts must be aligned nonnegative integers')
    mean_l, mean_v = n_l.mean(axis=-1), n_v.mean(axis=-1)
    total = mean_l + mean_v
    ratio = np.divide(mean_v, total, out=np.zeros_like(total), where=total > 0)
    return np.stack([np.log1p(mean_l), np.log1p(mean_v), ratio], axis=-1)


def check_replay(expected, observed):
    """Discrete identities exact; decoded quantities atol=1e-6, rtol=0."""
    differences = {}
    for key, actual in observed.items():
        target = np.asarray(expected[key])
        actual = np.asarray(actual)
        if target.shape != actual.shape:
            raise ValueError(f'P1 replay shape mismatch: {key}')
        if key in ('proposal_id', 'valid', 'frame_id'):
            same = np.array_equal(target, actual)
        else:
            same = np.allclose(target, actual, atol=1e-6, rtol=0, equal_nan=True)
            finite = np.isfinite(target) & np.isfinite(actual)
            differences[key] = float(np.max(np.abs(target[finite] - actual[finite]), initial=0))
        if not same:
            raise ValueError(f'P1 replay mismatch: {key}; do not fit on unpaired evidence')
    return differences


def features11(export, sidecar):
    for key in ('frame_id', 'proposal_id', 'seed', 'split_sha256'):
        if not np.array_equal(export[key], sidecar[key]):
            raise ValueError(f'support/P1 mismatch: {key}')
    extra = support_features(sidecar['n_l'], sidecar['n_v'])
    if extra.shape != export['valid'].shape + (3,):
        raise ValueError('support shape mismatch')
    if np.any(sidecar['n_l'][~export['valid']]) or np.any(sidecar['n_v'][~export['valid']]):
        raise ValueError('invalid proposals must have zero support counts')
    result = np.concatenate([export['features'], extra], axis=-1)
    if not np.isfinite(result[export['valid']]).all():
        raise ValueError('nonfinite valid features')
    result[~export['valid']] = 0
    return result


def decide_p2(rows):
    if len(rows) != 2 or {r['seed'] for r in rows} != {1024, 2048}:
        raise ValueError('decision needs seeds 1024 and 2048')
    p2 = [r['p2a'] for r in rows]
    safe = all(r['delta_3d_hard'] >= -.20 and r['delta_bev_moderate'] >= -.20 for r in p2)
    positive = all(r['delta_3d_moderate'] > 0 for r in p2)
    recovery = [r['recovery'] if r['recovery'] is not None else -np.inf for r in p2]
    outcome = 'no_go'
    if safe and positive and min(recovery) >= .30:
        outcome = 'strong_go'
    elif safe and positive and min(recovery) >= .20 and max(recovery) >= .30:
        outcome = 'weak_go'
    return {
        'outcome': outcome, 'safety_passed': safe,
        'p2_beats_p1_both_seeds': all(r['p2a']['3d_moderate'] > r['p1']['3d_moderate'] for r in rows),
        'scope': 'exploratory_reused_held_out',
    }
