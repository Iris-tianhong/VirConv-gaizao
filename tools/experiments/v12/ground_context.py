"""Conservative local LiDAR ground estimates and fixed-budget context selection."""
import numpy as np
from .virtual_point_filter import select_points


def ground_mask(virtual, real):
    mask = np.zeros(len(virtual), dtype=bool)
    if real is None or not len(real) or not len(virtual):
        return mask
    xyz = np.asarray(real)[:, :3]
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    # KITTI LiDAR coordinates: restrict seeds below sensor, rejecting car roofs.
    xyz = xyz[(xyz[:, 2] >= -3.) & (xyz[:, 2] <= -.5)]
    cells = np.floor(virtual[:, :2] / 8).astype(np.int64)
    real_cells = np.floor(xyz[:, :2] / 8).astype(np.int64)
    for cell in np.unique(cells, axis=0):
        pts = xyz[(real_cells == cell).all(axis=1)]
        if len(pts) < 30:
            continue
        low = np.percentile(pts[:, 2], 20)
        inliers = pts[pts[:, 2] <= low + .25]
        plane = None
        for _ in range(3):
            if len(inliers) < 15:
                plane = None
                break
            design = np.column_stack((inliers[:, :2], np.ones(len(inliers))))
            plane, _, rank, _ = np.linalg.lstsq(design, inliers[:, 2], rcond=None)
            if rank < 3 or np.linalg.norm(plane[:2]) > .25:
                plane = None
                break
            residual = pts[:, 2] - np.column_stack((pts[:, :2], np.ones(len(pts)))).dot(plane)
            inliers = pts[np.abs(residual) <= .15]
        if plane is None or len(inliers) < 20:
            continue
        # Require two-dimensional support and low residual; avoid extrapolation.
        if np.linalg.eigvalsh(np.cov(inliers[:, :2].T)).min() < .1:
            continue
        fit_error = inliers[:, 2] - np.column_stack((inliers[:, :2], np.ones(len(inliers)))).dot(plane)
        if np.sqrt(np.mean(fit_error**2)) > .1:
            continue
        ids = np.flatnonzero((cells == cell).all(axis=1))
        v = virtual[ids]
        supported = ((v[:, :2] >= inliers[:, :2].min(axis=0)) &
                     (v[:, :2] <= inliers[:, :2].max(axis=0))).all(axis=1)
        height = (v[:, 2] - np.column_stack((v[:, :2], np.ones(len(v)))).dot(plane)) / np.sqrt(1 + np.sum(plane[:2]**2))
        mask[ids] = supported & (np.abs(height) <= .2)
    return mask


def select_with_ground(xyz, bins, quotas, scores, seed, ground):
    # One point per 0.5 m XY cell in the reserved quota; random choice in cells.
    rng = np.random.RandomState(seed)
    keep = np.zeros(len(xyz), dtype=bool)
    for b, quota in enumerate(quotas):
        ids = rng.permutation(np.flatnonzero((bins == b) & ground))
        if not len(ids):
            continue
        cells = np.floor(xyz[ids, :2] / .5).astype(np.int64)
        _, first = np.unique(cells, axis=0, return_index=True)
        representatives = rng.permutation(ids[first])
        keep[representatives[:int(quota)//10]] = True
    # Fill from ALL remaining points, including ground when dense enough.
    remaining = quotas - np.bincount(bins[keep], minlength=len(quotas))
    ids = np.flatnonzero(~keep)
    keep[ids[select_points(bins[ids], remaining, seed, scores[ids])]] = True
    return keep
