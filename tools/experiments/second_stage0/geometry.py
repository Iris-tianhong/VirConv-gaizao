"""KITTI raw scan selection. Never infer rings after FOV filtering."""
import numpy as np


def scan_rings(points):
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Empty or non-finite scan")
    x, y = points[:, :2].T
    cuts = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0) &
                          (x[:-1] > 0) & (x[1:] > 0)) + 1
    sizes = np.diff(np.r_[0, cuts, len(x)])
    if not 32 <= len(sizes) <= 64 or sizes[:-1].min() < 64:
        raise ValueError("Unexpected raw KITTI scan order")
    return np.repeat(np.arange(len(sizes), dtype=np.uint8), sizes)


def inside(points, box):
    x, y, z, length, width, height, angle = box
    c, s = np.cos(angle), np.sin(angle)
    dx, dy = points[:, 0] - x, points[:, 1] - y
    return ((abs(dx*c + dy*s) <= length/2) &
            (abs(dy*c - dx*s) <= width/2) &
            (abs(points[:, 2] - z) <= height/2))


def split_points(points, rings, ground, boxes, names, frame):
    """Inputs already restricted to camera FOV and voxel range, in original order."""
    if ground.shape != (len(points),) or ground.dtype != np.bool_:
        raise ValueError("Invalid ground mask")
    base = rings % 4 == 0
    car = np.zeros(len(base), dtype=bool)
    occupied = np.zeros_like(car)
    counts = []
    for box, name in zip(boxes, names):
        hit = inside(points, box)
        occupied |= hit
        if name == 'Car':
            counts.append(int((hit & base).sum()))
            if np.hypot(*box[:2]) >= 40:
                car |= hit

    missing = ~base
    vehicle = missing & car & ~ground
    distance = np.hypot(points[:, 0], points[:, 1])
    road = missing & ground & ~occupied & (distance >= 40)
    # E4 matches E2 exactly by frame and 5 m point range, without replacement.
    # The random pool deliberately includes object points.
    bins = (distance // 5).astype(np.int32)
    random = np.zeros_like(base)
    rng = np.random.RandomState(1024 + int(frame))
    for b in np.unique(bins[vehicle]):
        pool = np.flatnonzero(missing & (bins == b))
        n = int((vehicle & (bins == b)).sum())
        random[rng.choice(pool, n, replace=False)] = True

    return dict(E0=np.ones_like(base), E1=base, E2=base | vehicle,
                E3=base | road, E4=base | random), counts
