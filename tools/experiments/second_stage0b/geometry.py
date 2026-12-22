"""Paired counterfactuals for the frozen SECOND detector, KITTI validation only."""
import numpy as np

from ..second_stage0.geometry import inside, scan_rings

SIGMA = (0.1, 0.2, 0.5, 1.0, 2.0)
FRACTION = (0.10, 0.25, 0.50, 0.75)
GROUPS = (('F0', 'F1', 'F2', 'F3', 'F4') +
          tuple(f'G{i}{kind}' for i in range(1, 6) for kind in 'PC') +
          ('H1', 'H2', 'H3', 'H4', 'I0'))
ALIASES = {'G0': 'F1', 'H5': 'F1'}
LIMITS = np.array([0, -40, -3, 70.4, 40, 1], dtype=np.float32)


def in_range(xyz):
    return ((xyz >= LIMITS[:3]) & (xyz < LIMITS[3:])).all(axis=1)


def prepare(dataset, info):
    """Same ring phase, FOV and GT convention as stage 0."""
    from pcdet.utils import box_utils

    fid = info['point_cloud']['lidar_idx']
    shape = info['image']['image_shape']
    cal = dataset.get_calib(fid)
    raw = dataset.get_lidar(fid)
    rings = scan_rings(raw)
    valid = in_range(raw[:, :3])
    valid[valid] = dataset.get_fov_flag(cal.lidar_to_rect(raw[valid, :3]), shape, cal)
    path = dataset.root_split_path / 'ground_patchworkpp' / (fid + '.npz')
    with np.load(str(path), allow_pickle=False) as data:
        ground = data['ground_mask']
    if ground.shape != (len(raw),) or ground.dtype != np.bool_:
        raise ValueError('Ground mask mismatch at ' + fid)

    ann = info['annos']
    car = ann['name'] == 'Car'
    labeled = ann['name'] != 'DontCare'
    camera = np.column_stack((ann['location'][labeled], ann['dimensions'][labeled],
                              ann['rotation_y'][labeled]))
    cars = box_utils.boxes3d_kitti_camera_to_lidar(camera, cal)[car[labeled]]
    bbox = ann['bbox'][car]
    moderate = ((ann['occluded'][car] <= 1) & (ann['truncated'][car] <= .3)
                & (bbox[:, 3] - bbox[:, 1] > 25))
    return (fid, cal, shape, int(rings[-1]) + 1, cars, moderate,
            raw[valid], rings[valid] % 4 == 0, ground[valid])


def select(points, base, ground, cars):
    """Count original E1 hits including ground. Only missing non-ground points are added."""
    bands = [np.zeros_like(base) for _ in range(3)]
    counts = []
    owner = np.full(len(base), -1, dtype=np.int32)
    for i, box in enumerate(cars):
        mask = inside(points, box)
        counts.append(int((base & mask).sum()))
        band = int(np.searchsorted([20., 40.], np.hypot(*box[:2]), side='right'))
        added = mask & ~base & ~ground
        bands[band] |= added
        if band == 2:
            owner[added & (owner < 0)] = i
    near, mid, far = bands
    masks = dict(F0=base, F1=base | far, F2=base | mid,
                 F3=base | mid | far, F4=base | near | mid | far)
    return masks, owner, counts


def ray_slopes(cal, xyz):
    """LiDAR displacement per metre of rectified camera Z at fixed P2 pixel."""
    rotation = cal.R0.astype(float) @ cal.V2C[:, :3]
    translation = cal.R0.astype(float) @ cal.V2C[:, 3]
    p = cal.P2.astype(float)
    camera_center = np.linalg.solve(p[:, :3], -p[:, 3])
    ray = xyz.astype(float) @ rotation.T + translation - camera_center
    if (ray[:, 2] <= 0).any():
        raise ValueError('Non-positive projection depth')
    return (ray / ray[:, 2:3]) @ np.linalg.inv(rotation).T


def variants(points, masks, owner, cal, frame, seed, groups):
    """Yield (name, input XYZI, clipped count, applied Z residual before clipping)."""
    idx = np.flatnonzero(owner >= 0)
    vehicle = owner[idx]
    reference = points[masks['F1']]
    positions = np.flatnonzero(owner[masks['F1']] >= 0)
    rng = np.random.RandomState((seed + int(frame)) % 2**32)
    independent = rng.standard_normal(len(idx))
    instances, inverse = np.unique(vehicle, return_inverse=True)
    shared = rng.standard_normal(len(instances))[inverse]
    ranks = rng.random_sample(len(idx))
    slopes = ray_slopes(cal, points[idx, :3]) if len(idx) else np.empty((0, 3))
    for name in groups:
        delta = np.empty(0)
        dropped = 0
        if name in masks:
            data = points[masks[name]]
        elif name == 'I0':
            data = reference.copy()
            data[positions, 3] = 0.
        elif name.startswith('H'):
            mask = masks['F0'].copy()
            mask[idx[ranks < FRACTION[int(name[1])-1]]] = True
            data = points[mask]
        else:
            delta = SIGMA[int(name[1])-1] * (shared if name.endswith('C') else independent)
            data = reference.copy()
            data[positions, :3] += slopes * delta[:, None]
            valid = in_range(data[positions, :3])
            dropped = int((~valid).sum())
            if dropped:
                data = np.delete(data, positions[~valid], axis=0)
        yield name, data, dropped, delta
