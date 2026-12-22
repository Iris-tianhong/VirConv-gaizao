"""CPU-only summaries for checkpoint diagnostics (not official KITTI AP)."""
import csv
import json
import numpy as np


BINS = ((0, 30), (30, 50), (50, 70.4))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite diagnostic values')
    return dict(n=len(values), mean=float(values.mean()) if len(values) else None,
                p10=float(np.percentile(values, 10)) if len(values) else None,
                median=float(np.median(values)) if len(values) else None,
                p90=float(np.percentile(values, 90)) if len(values) else None)


def ground_summary(parts):
    rows = []
    for (variant, lo), errors in sorted(parts.items()):
        errors = np.concatenate(errors) if errors else np.empty(0)
        stats = distribution(np.abs(errors))
        rows.append(dict(variant=variant, x_min=lo, count=stats['n'], mae=stats['mean'],
                         p90=stats['p90'], bias=float(errors.mean()) if len(errors) else None))
    return rows


def score_match(ious, scores, threshold):
    """Prediction-score descending, best remaining GT IoU; ties retain index order."""
    ious, scores = np.asarray(ious), np.asarray(scores)
    if ious.ndim != 2 or ious.shape[0] != len(scores):
        raise ValueError('IoU/score shape mismatch')
    if not np.isfinite(ious).all() or not np.isfinite(scores).all():
        raise ValueError('Non-finite IoU or score')
    matched = np.full(ious.shape[1], -1, dtype=np.int64)
    for pi in np.argsort(-scores, kind='mergesort'):
        candidates = np.flatnonzero(matched < 0)
        if not len(candidates):
            break
        gi = candidates[np.argmax(ious[pi, candidates])]
        if ious[pi, gi] >= threshold:
            matched[gi] = pi
    return matched


def detection_rows(frame, gt, difficulty, predictions, scores, iou3d, iou_bev, bounds):
    """Match all Car GT first, then select GT by original LiDAR center XY."""
    rows = []
    inside = ((gt[:, 0] >= bounds[0]) & (gt[:, 0] < bounds[3]) &
              (gt[:, 1] >= bounds[1]) & (gt[:, 1] < bounds[4]))
    for mode, ious in (('3d_0.7', iou3d), ('bev_0.7', iou_bev)):
        matched = score_match(ious, scores, .7)
        for gi in np.flatnonzero(inside):
            pi = int(matched[gi])
            row = dict(frame=frame, gt_index=int(gi), mode=mode, x=float(gt[gi, 0]),
                       difficulty=int(difficulty[gi]), matched=pi >= 0, score=None,
                       iou=None, xy_error=None, z_error=None, z_signed=None)
            if pi >= 0:
                delta = predictions[pi, :3] - gt[gi, :3]
                row.update(score=float(scores[pi]), iou=float(ious[pi, gi]),
                           xy_error=float(np.linalg.norm(delta[:2])),
                           z_error=float(abs(delta[2])), z_signed=float(delta[2]))
            rows.append(row)
    return rows


def detection_summary(rows):
    result = []
    for mode in ('3d_0.7', 'bev_0.7'):
        for population in ('all_car', 'moderate_eligible'):
            for lo, hi in BINS:
                subset = [r for r in rows if r['mode'] == mode and lo <= r['x'] < hi and
                          (population == 'all_car' or r['difficulty'] in (0, 1))]
                hits = [r for r in subset if r['matched']]
                xy, z = distribution([r['xy_error'] for r in hits]), distribution([r['z_error'] for r in hits])
                result.append(dict(mode=mode, population=population, x_min=lo, gt=len(subset),
                                   matched=len(hits), missed=len(subset)-len(hits),
                                   recall=len(hits)/len(subset) if subset else None,
                                   xy_mae=xy['mean'], xy_p90=xy['p90'], z_mae=z['mean'], z_p90=z['p90']))
    return result


def paired_detection(left, right):
    key = lambda r: (r['frame'], r['gt_index'], r['mode'])
    a, b = {key(r): r for r in left}, {key(r): r for r in right}
    if set(a) != set(b):
        raise ValueError('Paired GT populations differ')
    pairs = []
    for k in sorted(a):
        x, y = a[k], b[k]
        if x['x'] != y['x'] or x['difficulty'] != y['difficulty']:
            raise ValueError('Paired GT attributes differ')
        pairs.append(dict(x=x['x'], difficulty=x['difficulty'], mode=x['mode'],
                          left=x['matched'], right=y['matched'],
                          xy_delta=y['xy_error']-x['xy_error'] if x['matched'] and y['matched'] else None,
                          z_delta=y['z_error']-x['z_error'] if x['matched'] and y['matched'] else None))
    rows = []
    for mode in ('3d_0.7', 'bev_0.7'):
        for population in ('all_car', 'moderate_eligible'):
            for lo, hi in BINS:
                selected = [r for r in pairs if r['mode'] == mode and lo <= r['x'] < hi and
                            (population == 'all_car' or r['difficulty'] in (0, 1))]
                both = [r for r in selected if r['left'] and r['right']]
                rows.append(dict(mode=mode, population=population, x_min=lo, gt=len(selected), both=len(both),
                                 left_only=sum(r['left'] and not r['right'] for r in selected),
                                 right_only=sum(r['right'] and not r['left'] for r in selected),
                                 neither=sum(not r['left'] and not r['right'] for r in selected),
                                 common_xy_mae_delta=distribution([r['xy_delta'] for r in both])['mean'],
                                 common_z_mae_delta=distribution([r['z_delta'] for r in both])['mean']))
    return rows


def gradient_stats(ground, detection, weight):
    """None is disconnected; a connected zero tensor is reported separately."""
    import torch
    gg = dd = dot = 0.
    for g, d in zip(ground, detection):
        if g is not None:
            if not torch.isfinite(g).all():
                raise ValueError('Non-finite Ground gradient')
            gg += g.detach().double().square().sum().item()
        if d is not None:
            if not torch.isfinite(d).all():
                raise ValueError('Non-finite Detection gradient')
            dd += d.detach().double().square().sum().item()
        if g is not None and d is not None:
            dot += (g.detach().double()*d.detach().double()).sum().item()
    gn, dn = gg**.5, dd**.5
    return dict(ground_connected=sum(g is not None for g in ground),
                detection_connected=sum(d is not None for d in detection),
                ground_norm=gn, weighted_ground_norm=weight*gn, detection_norm=dn,
                raw_ratio=gn/dn if dn > 0 else None,
                weighted_ratio=weight*gn/dn if dn > 0 else None,
                cosine=dot/(gn*dn) if gn > 0 and dn > 0 else None)
