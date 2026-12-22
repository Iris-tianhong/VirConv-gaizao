"""Candidate weighting, ground support summaries and exact WBF membership bookkeeping."""
import numpy as np


def distance_bin(x):
    x = np.asarray(x)
    return np.where((x >= 0) & (x < 30), 0,
                    np.where((x >= 30) & (x < 50), 1,
                             np.where((x >= 50) & (x < 70.4), 2, -1)))


def vehicle_weights(frames, gt_indices, bins):
    """Each GT contributes equally within its bin; each of three bins sums to 1/3."""
    if not (len(frames) == len(gt_indices) == len(bins)):
        raise ValueError('Weight metadata length mismatch')
    keys = [(str(f), int(g)) for f, g in zip(frames, gt_indices)]
    counts, groups = {}, {b: set() for b in range(3)}
    key_bins = {}
    for k, b in zip(keys, bins):
        if b not in groups:
            raise ValueError('Unsupported distance bin')
        if k in key_bins and key_bins[k] != b:
            raise ValueError('One GT assigned to multiple distance bins')
        key_bins[k] = b
        counts[k] = counts.get(k, 0)+1
        groups[int(b)].add(k)
    if any(not v for v in groups.values()):
        raise ValueError('All three bins must contain supported GT vehicles')
    return np.array([1./(3*len(groups[int(b)])*counts[k]) for k, b in zip(keys, bins)], np.float64)


def support_stats(tokens, mask):
    t = tokens[mask]
    if not len(t):
        return dict(points=0, quadrants=0, xy_span_m=0., median_bottom_offset_m=None)
    quadrant = (t[:, 0] >= 0).astype(int)+2*(t[:, 1] >= 0).astype(int)
    return dict(points=len(t), quadrants=len(np.unique(quadrant)),
                xy_span_m=float(np.linalg.norm(np.ptp(t[:, :2]*10, axis=0))),
                median_bottom_offset_m=float(np.median(t[:, 2]*3)))


def wbf_members(boxes, scores, overlap_fn, iou_thresh=.85, retain_low=False, score_thresh=.4):
    """Mirror compute_WBF grouping/order only. Callback receives (1,7),(N,7).

    The project compares to the *initial* cluster box until its final averaging.
    Returned indices refer to pre-WBF candidates. Actual outputs must be verified
    against project replay; this function never replaces project postprocessing.
    """
    keep = np.flatnonzero(scores > score_thresh)
    order = keep[scores[keep].argsort()[::-1]]
    seeds, clusters, retained = [], [], []
    for pi in order:
        if not seeds:
            seeds.append(int(pi)); clusters.append([int(pi)])
            continue
        ious = np.asarray(overlap_fn(boxes[pi:pi+1, :7], boxes[seeds, :7]))
        best = int(np.argmax(ious[0])); value = float(ious[0, best])
        if value >= iou_thresh:
            clusters[best].append(int(pi))
        elif .1 <= value < iou_thresh and scores[pi] > score_thresh and retain_low:
            if max(scores[clusters[best]])-scores[pi] < .2:
                retained.append([int(pi)])
        elif .03 <= value < .1 and retain_low:
            continue
        elif not retain_low and .03 <= value < iou_thresh:
            continue
        else:
            seeds.append(int(pi)); clusters.append([int(pi)])
    return retained+clusters
