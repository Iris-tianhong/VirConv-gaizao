"""16-beam inputs and matched held-out LiDAR rays. No Torch dependency."""
import numpy as np

from ..second_stage0.geometry import inside, scan_rings
from ..second_stage0b.geometry import in_range, ray_slopes, select

H, W = 352, 1216
PROTOCOL = 'penet-c2-ring0-step4-bottom352x1216-P2-nearest-v1'


def crop(shape):
    h, w = map(int, shape[:2])
    if h < H or w < W:
        raise ValueError('Image smaller than 352x1216')
    return h - H, round((w - W) / 2)


def project(cal, shape, points):
    """Return rounded crop pixel (-1 outside), plus rectified camera Z in metres."""
    top, left = crop(shape)
    rotation = cal.R0.astype(float) @ cal.V2C[:, :3]
    xyz = points[:, :3] @ rotation.T + cal.R0.astype(float) @ cal.V2C[:, 3]
    p = xyz @ cal.P2[:, :3].T + cal.P2[:, 3]
    good = (xyz[:, 2] > 0) & (p[:, 2] > 0)
    uv = np.floor(p[:, :2] / np.where(good, p[:, 2], 1.)[:, None] + .5)
    u, v = uv[:, 0] - left, uv[:, 1] - top
    good &= (u >= 0) & (v >= 0) & (u < W) & (v < H)
    return np.where(good, v * W + u, -1).astype(np.int64), xyz[:, 2]


def raster(pixel, z):
    image = np.full(H*W, np.inf)
    ok = pixel >= 0
    np.minimum.at(image, pixel[ok], z[ok])
    return image


def sparse16(cal, shape, raw):
    kept = raw[scan_rings(raw) % 4 == 0]
    depth = raster(*project(cal, shape, kept))
    depth[~np.isfinite(depth)] = 0.
    return depth.reshape(H, W).astype(np.float32)


def held_out(cal, shape, raw, points, base):
    # All returns, including those outside the detector range, can occlude a target.
    rings = scan_rings(raw)
    pixel, z = project(cal, shape, raw)
    first = raster(pixel, z)
    seen = np.zeros(H*W, dtype=bool)
    seen[pixel[(rings % 4 == 0) & (pixel >= 0)]] = True
    px, depth = project(cal, shape, points)
    ids = np.flatnonzero(~base & (px >= 0))
    ids = ids[~seen[px[ids]] & (np.abs(depth[ids] - first[px[ids]]) < 1e-6)]
    # One reference per pixel, even for duplicate raw returns.
    ids = ids[np.unique(px[ids], return_index=True)[1]]
    valid = np.zeros(len(points), dtype=bool)
    valid[ids] = True
    return valid, px, depth


def compare_frame(cal, shape, raw, points, base, ground, cars, prediction):
    """Oracle positions only. Never filter predictions by error or GT box membership."""
    if prediction.shape != (H, W) or not np.isfinite(prediction).all():
        raise ValueError('Invalid cached depth')
    masks, _, counts = select(points, base, ground, cars)
    visible, px, z = held_out(cal, shape, raw, points, base)
    predicted = np.zeros(len(points), dtype=float)
    predicted[visible] = prediction.ravel()[px[visible]]
    valid = visible & (predicted > 0)
    err = predicted - z
    candidates = (masks['F3'] & ~base & valid)
    xyz = points[candidates, :3].astype(float)
    if len(xyz):
        xyz += ray_slopes(cal, xyz) * err[candidates, None]
    virtual = points.copy()
    virtual[candidates, :3] = xyz
    virtual[candidates, 3] = 0
    oracle = points.copy()
    oracle[candidates, 3] = 0
    keep = in_range(virtual[:, :3])
    groups = {'B0': points[base]}
    log = {'B0': (0, 0, 0, 0, 0)}
    errors = {'scene': (int((~base).sum()), int(visible.sum()), err[valid])}
    for i, band in enumerate(('far', 'mid', 'both'), 1):
        target = masks['F' + str(i)] & ~base
        match = target & valid
        errors[band] = (int(target.sum()), int((target & visible).sum()), err[match])
        for key, cloud, selected in [('P', virtual, match & keep), ('O', oracle, match)]:
            group = key + str(i)
            groups[group] = cloud[base | selected]
            log[group] = (*errors[band][:2], int(match.sum()),
                          int(match.sum()-selected.sum()), int(selected.sum()))
    instances = []
    for i, box in enumerate(cars):
        dist = float(np.hypot(*box[:2]))
        if dist < 20:
            continue
        hit = inside(points, box) & ~ground & ~base
        e = err[hit & valid]
        instances.append((i, dist, counts[i], int(hit.sum()), int((hit & visible).sum()),
                          len(e), float(e.mean()) if len(e) else None,
                          float(e.std()) if len(e) >= 2 else None))
    return groups, counts, log, errors, instances


def depth_metrics(arrays, instances):
    total = sum(t for t, _, _ in arrays)
    visible = sum(v for _, v, _ in arrays)
    e = np.concatenate([e for _, _, e in arrays])
    a = np.abs(e)
    result = dict(targets=total, visible=visible, valid=len(e),
                  coverage=len(e)/total if total else None)
    if len(e):
        result.update(rmse_m=float(np.sqrt(np.mean(e**2))), mae_m=float(a.mean()),
                      bias_m=float(e.mean()), p90_abs_m=float(np.percentile(a, 90)),
                      lt_10cm=float((a < .1).mean()), lt_20cm=float((a < .2).mean()),
                      gt_50cm=float((a > .5).mean()), gt_1m=float((a > 1).mean()))
    if instances is not None:
        multi = [v for v in instances if v[5] >= 2]
        result.update(instances=len(instances), instances_ge2=len(multi))
        if multi:
            n, bias, residual = np.asarray([v[5:] for v in multi], dtype=float).T
            result.update(instance_mae_of_mean_m=float(np.abs(bias).mean()),
                          offset_rms_m=float(np.sqrt(np.average(bias**2, weights=n))),
                          residual_rms_m=float(np.sqrt(np.average(residual**2, weights=n))),
                          ge2_rmse_m=float(np.sqrt(np.average(bias**2 + residual**2, weights=n))))
    return result
