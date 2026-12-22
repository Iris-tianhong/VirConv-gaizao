"""NumPy geometry for the frozen-detector Z probe. No GT used for ground input."""
import hashlib
import numpy as np


def ground_tokens(boxes, ground, count=64, margin=4.):
    tokens = np.zeros((len(boxes), count, 4), np.float32)
    mask = np.zeros((len(boxes), count), bool)
    for i, b in enumerate(boxes):
        if np.any(b[3:6] <= 0):
            continue  # preserve padded candidates in replay, never correct them
        delta = ground[:, :3] - b[:3]
        c, s = np.cos(b[6]), np.sin(b[6])
        x, y = delta[:, 0]*c+delta[:, 1]*s, -delta[:, 0]*s+delta[:, 1]*c
        outer = (abs(x) <= b[3]/2+margin) & (abs(y) <= b[4]/2+margin)
        outside = (abs(x) > b[3]/2+.2) | (abs(y) > b[4]/2+.2)
        ids = np.flatnonzero(outer & outside)
        if not len(ids):
            continue
        # Deterministic angular coverage, not random nearest-point sampling.
        order = np.lexsort((ids, x[ids]**2+y[ids]**2, np.arctan2(y[ids], x[ids])))
        ids = ids[order]
        ids = ids[np.linspace(0, len(ids)-1, min(count, len(ids))).astype(int)]
        n = len(ids)
        tokens[i, :n] = np.column_stack((x[ids]/10, y[ids]/10,
                                       (delta[ids, 2]+b[5]/2)/3,
                                       np.sqrt(x[ids]**2+y[ids]**2)/10))
        mask[i, :n] = True
    return tokens, mask


def partition(frame):
    # Detector has seen both partitions; this holds out probe fitting only.
    return 'tune' if int(hashlib.sha256(('v15:'+frame).encode()).hexdigest()[:8], 16) % 5 == 0 else 'fit'


def shuffled_ground(tokens, mask, boxes):
    out, valid = tokens.copy(), mask.copy()
    moved = 0
    for lo, hi in ((0, 30), (30, 50), (50, 70.4)):
        ids = np.flatnonzero((boxes[:, 0] >= lo) & (boxes[:, 0] < hi) & (mask.sum(1) >= 3))
        if len(ids) > 1:
            donor = np.roll(ids, 1)
            out[ids], valid[ids] = tokens[donor], mask[donor]
            moved += len(ids)
    return out, valid, moved
