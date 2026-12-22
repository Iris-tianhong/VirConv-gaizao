"""Fixed-prediction localization interventions; CPU NumPy, not KITTI AP."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


VARIANTS = {'original': (), 'z': (2,), 'bottom': (), 'h': (5,), 'zh': (2, 5), 'xy': (0, 1)}
BINS = ((0, 30), (30, 50), (50, 70.4))


def match(iou, scores, threshold):
    result = np.full(iou.shape[1], -1, dtype=np.int64)
    for pi in np.argsort(-scores, kind='mergesort'):
        free = np.flatnonzero(result < 0)
        if not len(free):
            break
        gi = free[np.argmax(iou[pi, free])]
        if iou[pi, gi] >= threshold:
            result[gi] = pi
    return result


def corners(box):
    xy = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * box[3:5] / 2
    c, s = np.cos(box[6]), np.sin(box[6])
    return xy.dot(np.array([[c, s], [-s, c]])) + box[:2]


def intersection(a, b, margin=0.):
    """Convex rectangle clipping in float64, counterclockwise vertices."""
    polygon = list(a)
    for u, v in zip(b, np.roll(b, -1, axis=0)):
        if not polygon:
            break
        old, polygon = polygon, []
        prev = old[-1]
        dp = np.cross(v-u, prev-u)
        for point in old:
            dc = np.cross(v-u, point-u)
            if (dc >= 0) != (dp >= 0):
                polygon.append(prev + (point-prev) * dp / (dp-dc))
            if dc >= 0:
                polygon.append(point)
            prev, dp = point, dc
    # Match repository CUDA check_in_box2d: admit corners within 1 cm.
    # Keep real edge intersections; do NOT expand the whole rectangle.
    if margin:
        for vertices, box in ((a, b), (b, a)):
            for point in vertices:
                if all(np.cross(v-u, point-u) >= -margin*np.linalg.norm(v-u)
                       for u, v in zip(box, np.roll(box, -1, axis=0))):
                    polygon.append(point)
        if polygon:
            polygon = np.unique(np.asarray(polygon), axis=0)
            center = polygon.mean(0)
            polygon = polygon[np.argsort(np.arctan2(polygon[:, 1]-center[1], polygon[:, 0]-center[0]))]
    if len(polygon) < 3:
        return 0.
    # Translate before shoelace to avoid cancellation at long range.
    p = np.asarray(polygon) - polygon[0]
    return abs(np.sum(p[:, 0]*np.roll(p[:, 1], -1)-p[:, 1]*np.roll(p[:, 0], -1)))/2


def areas(pred, gt):
    out = np.zeros((len(pred), len(gt)))
    pc, gc = [corners(p) for p in pred], [corners(g) for g in gt]
    for i, p in enumerate(pc):
        for j, g in enumerate(gc):
            if np.all(p.max(0)+.02 >= g.min(0)) and np.all(g.max(0)+.02 >= p.min(0)):
                out[i, j] = intersection(p, g, margin=.01)
    return out


def iou3d(pred, gt, overlap):
    low = np.maximum(pred[:, None, 2]-pred[:, None, 5]/2, gt[None, :, 2]-gt[None, :, 5]/2)
    high = np.minimum(pred[:, None, 2]+pred[:, None, 5]/2, gt[None, :, 2]+gt[None, :, 5]/2)
    volume = overlap * np.maximum(0, high-low)
    union = np.prod(pred[:, 3:6], axis=1)[:, None] + np.prod(gt[:, 3:6], axis=1)[None, :] - volume
    return volume / np.maximum(union, 1e-12)


def intervene(pred, gt, association, variant):
    result = pred.copy()
    gi = np.flatnonzero(association >= 0)
    pi = association[gi]
    for column in VARIANTS[variant]:
        result[pi, column] = gt[gi, column]
    if variant == 'bottom':
        result[pi, 2] = gt[gi, 2] - gt[gi, 5]/2 + pred[pi, 5]/2
    return result


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(source, out):
    source, out = Path(source), Path(out)
    protocol = json.loads((source/'protocol.json').read_text(encoding='utf-8'))
    if protocol['status'] != 'complete' or protocol.get('partial'):
        raise ValueError('Requires complete non-partial input')
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='running', source=str(source.resolve()), variants=VARIANTS,
                    bottom_definition='z_new = gt_z - gt_h/2 + pred_h/2; all other fields unchanged',
                    association_thresholds=[.5, .7], evaluation_iou=.7,
                    score_threshold=protocol['score_threshold'], coordinate='LiDAR geometric center xyz,l,w,h,yaw',
                    scope='post-WBF fixed filtered Car predictions; custom recall, NOT AP or global upper bound',
                    matching='score-descending one-to-one BEV association, fixed before intervention; 3D rematch after intervention',
                    source_protocol=protocol)
    def save():
        (out/'protocol.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    save()
    summaries, details, audit = [], [], {}
    expected_ids = None
    for model in protocol['output_names']:
        files = sorted((source/model/'detections').glob('*.npz'))
        ids = [p.stem for p in files]
        if not files or (expected_ids is not None and ids != expected_ids):
            raise ValueError('Missing or unpaired frames')
        expected_ids = ids
        counts = {}
        digest = hashlib.sha256()
        max_delta, disagreements, geom_delta = 0., 0, 0.
        for index, path in enumerate(files):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
            with np.load(str(path)) as data:
                p, g, scores, bev, old = [data[k].astype(np.float64) for k in
                                         ('predictions', 'gt', 'scores', 'iou_bev', 'iou3d')]
            if p.shape != (len(scores), 7) or g.ndim != 2 or g.shape[1] != 7:
                raise ValueError('Invalid box shape')
            if bev.shape != (len(p), len(g)) or old.shape != bev.shape:
                raise ValueError('Invalid IoU shape')
            if not all(np.isfinite(x).all() for x in (p, g, scores, bev, old)):
                raise ValueError('Nonfinite input')
            if np.any(p[:, 3:6] <= 0) or np.any(g[:, 3:6] <= 0) or np.any(scores < protocol['score_threshold']-1e-6):
                raise ValueError('Invalid dimensions or score')
            # Recover intersection area exactly from exported BEV IoU for unchanged XY.
            summed_area = (p[:, 3]*p[:, 4])[:, None]+(g[:, 3]*g[:, 4])[None, :]
            overlap = bev*summed_area/(1+bev)
            original = iou3d(p, g, overlap)
            if original.size:
                max_delta = max(max_delta, float(np.max(abs(original-old))))
            base = match(original, scores, .7)
            disagreements += int(np.sum(base != match(old, scores, .7)))
            if index < 20:
                independent = areas(p, g)
                if independent.size:
                    geom_delta = max(geom_delta, float(np.max(abs(independent-overlap))))
            for threshold in (.5, .7):
                association = match(bev, scores, threshold)
                for variant in VARIANTS:
                    changed = intervene(p, g, association, variant)
                    modified_area = areas(changed, g) if variant == 'xy' else overlap
                    matrix = iou3d(changed, g, modified_area)
                    hits = match(matrix, scores, .7)
                    bounds = protocol['xy_bounds']
                    for lo, hi in BINS:
                        mask = ((g[:, 0] >= max(lo, bounds[0])) & (g[:, 0] < min(hi, bounds[3])) &
                                (g[:, 1] >= bounds[1]) & (g[:, 1] < bounds[4]))
                        before, after = base[mask] >= 0, hits[mask] >= 0
                        key = (threshold, variant, lo, hi)
                        values = np.array([mask.sum(), np.sum(association[mask] >= 0), before.sum(), after.sum(),
                                           np.sum(~before & after), np.sum(before & ~after)], dtype=np.int64)
                        counts[key] = counts.get(key, np.zeros(6, dtype=np.int64)) + values
                    # Far per-GT transitions retain traceability without dumping all matrices.
                    for gi in np.flatnonzero((g[:, 0] >= 50) & (g[:, 0] < 70.4) &
                                             (g[:, 1] >= bounds[1]) & (g[:, 1] < bounds[4])):
                        details.append(dict(model=model, frame=path.stem, gt_index=int(gi),
                                            threshold=threshold, variant=variant, association=int(association[gi]),
                                            before=int(base[gi]), after=int(hits[gi])))
            if (index+1) % 500 == 0:
                print('{}: {}/{}'.format(model, index+1, len(files)), flush=True)
        if max_delta > 1e-4 or disagreements or geom_delta > .01:
            raise ValueError('Geometry audit failed: {}'.format((max_delta, disagreements, geom_delta)))
        audit[model] = dict(frames=len(files), source_sha256=digest.hexdigest(),
                            original_iou_max_error=max_delta, original_match_disagreements=disagreements,
                            independent_area_max_error_first20=geom_delta)
        for (threshold, variant, lo, hi), c in sorted(counts.items()):
            n, associated, before, after, rescued, lost = map(int, c)
            summaries.append(dict(model=model, threshold=threshold, variant=variant, x_min=lo, x_max=hi,
                                  gt=n, associated=associated, coverage=associated/n if n else 0,
                                  baseline_hits=before, hits=after, rescued=rescued, lost=lost,
                                  delta_hits=after-before, recall=after/n if n else 0,
                                  delta_recall_pp=100*(after-before)/n if n else 0))
    write_csv(out/'summary.csv', summaries)
    write_csv(out/'far_transitions.csv', details)
    manifest.update(status='complete', audit=audit)
    save()
    print('Complete: '+str(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='v14 diagnostic directory containing protocol.json')
    parser.add_argument('--out', required=True, help='New output directory; existing directory is refused')
    args = parser.parse_args()
    run(args.source, args.out)
