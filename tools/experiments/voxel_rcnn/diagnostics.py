"""Offline diagnostics, separate from KITTI's official AP and ignore protocol."""
import csv
from collections import Counter, defaultdict

import numpy as np
import torch


def capture_frame(fid, batch, result):
    if batch['cls_preds_normalized']:
        raise ValueError('Expected raw RCNN logits')
    rois = batch['rois'][0]
    boxes = batch['batch_box_preds'][0]
    scores = batch['batch_cls_preds'][0].reshape(-1).sigmoid()
    rpn_scores = batch['roi_scores'][0].sigmoid()
    packed = torch.cat([rois, boxes, scores[:, None], rpn_scores[:, None]], 1).cpu().numpy()
    if packed.shape != (100, 16) or not np.isfinite(packed).all():
        raise ValueError('Invalid two-stage output ' + fid)
    # Preserve proposal row identity even when scores tie.
    keep = []
    for box, score in zip(result['boxes_lidar'], result['score']):
        ids = np.flatnonzero((packed[:, 7:14] == box).all(1) & (packed[:, 14] == score))
        keep.append(next(int(i) for i in ids if i not in keep))
    return dict(frame_id=fid, roi=packed[:, :7], refined=packed[:, 7:14],
                scores=packed[:, 14], roi_scores=packed[:, 15], final_ids=np.array(keep, dtype=int))


def gpu_iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float32)
    from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu
    x, y = [torch.as_tensor(t, device='cuda', dtype=torch.float32).contiguous() for t in (a, b)]
    return boxes_iou3d_gpu(x, y).cpu().numpy()


def distance_bin(x):
    if x < 0 or x > 70.4:
        return 'outside'
    return ('0-20', '20-40', '40-50', '50-70.4')[int(np.searchsorted([20, 40, 50], x, side='right'))]


def points_bin(n):
    if n < 0:
        raise ValueError('Missing real point count')
    return ('0', '1-5', '6-15', '16-30', '31-50', '51+')[int(np.searchsorted([0, 5, 15, 30, 50], n))]


def assign(ious, scores, threshold):
    """Score-ordered, one-to-one assignment. Rows are predictions, columns are GT."""
    free = np.ones(ious.shape[1], dtype=bool)
    pairs = {}
    for i in np.argsort(-scores, kind='stable'):
        valid = np.flatnonzero(free & (ious[i] >= threshold))
        if len(valid):
            j = int(valid[ious[i, valid].argmax()])
            pairs[int(i)] = j
            free[j] = False
    return pairs


def frame_rows(stage, ann, iou=gpu_iou):
    names = np.asarray(ann['name'])
    ids = np.flatnonzero(names == 'Car')
    vans = np.flatnonzero(names == 'Van')
    idx = ann['index'][np.r_[ids, vans]]
    if (idx < 0).any():
        raise ValueError('Invalid GT index')
    gt = ann['gt_boxes_lidar'][idx, :7]
    n = len(stage['roi'])
    ro, ref = np.split(iou(np.vstack([stage['roi'], stage['refined']]), gt), [n])
    scores, kept = stage['scores'], stage['final_ids']
    passed = np.flatnonzero(scores >= .3)
    paired = assign(ref[kept, :len(ids)], scores[kept], .7)
    hit = {j: int(kept[i]) for i, j in paired.items()}
    detections = []
    for i, k in enumerate(kept):
        if i in paired:
            x = gt[paired[i], 0]
        elif np.any(ref[k, len(ids):] >= .7):
            continue
        else:
            x = stage['refined'][k, 0]
        detections.append((distance_bin(x), float(scores[k]), int(i in paired), stage['refined'][k]))
    rows = []
    for j, a in enumerate(ids):
        best = int(ro[:, j].argmax())
        refined = int(ref[:, j].argmax())
        before, after = float(ro[best, j]), float(ref[refined, j])
        scored = float(ref[passed, j].max(initial=0.))
        final = float(ref[kept, j].max(initial=0.))
        if j in hit:
            reason = 'hit'
        elif final >= .7:
            reason = 'assignment'
        elif scored >= .7:
            reason = 'nms'
        elif after >= .7:
            reason = 'low_score'
        elif before < .3:
            reason = 'weak_or_no_roi'
        else:
            reason = 'localization'
        count = int(ann['num_points_in_gt'][a])
        rows.append(dict(frame_id=stage['frame_id'], gt_index=int(a), x_m=float(gt[j, 0]),
                         distance=distance_bin(gt[j, 0]), points=count, support=points_bin(count),
                         occlusion=int(ann['occluded'][a]), difficulty=int(ann['difficulty'][a]),
                         roi_iou=before, roi_score=float(stage['roi_scores'][best]),
                         same_roi_after=float(ref[best, j]), refined_iou=after,
                         refined_score=float(scores[refined]), scored_iou=scored, final_iou=final,
                         hit=int(j in hit), matched_iou=float(ref[hit[j], j]) if j in hit else 0.,
                         reason=reason))
    return rows, detections


def write_csv(path, rows):
    if not rows:
        raise ValueError('No rows for ' + str(path))
    with path.open('w', newline='', encoding='utf8') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def diagnostic_ap(items, n):
    # Interpolated precision at 40 recall positions. Tied scores share one cutoff.
    if not items:
        return 0.
    a = np.asarray(sorted(items, key=lambda x: -x[0]))
    end = np.r_[a[:-1, 0] != a[1:, 0], True]
    tp = a[:, 1].cumsum()[end]
    prec = tp / (np.flatnonzero(end) + 1)
    return float(100 * np.mean([prec[tp * 40 >= k * n].max(initial=0.) for k in range(1, 41)]))


def grouped(rows, dets):
    groups = defaultdict(list)
    for r in rows:
        groups['all', 'Car'].append(r)
        for key in ('distance', 'support', 'occlusion'):
            groups[key, r[key]].append(r)
    out = []
    for (key, value), data in groups.items():
        count = len(data)
        hits = sum(d['hit'] for d in data)
        row = dict(group=key, bin=value, gt=count, hits=hits, recall=hits/count,
                   mean_matched_iou=sum(d['matched_iou'] for d in data)/hits if hits else '',
                   diagnostic_ap40=diagnostic_ap(dets[key, value], count) if key in ('distance', 'all') else '')
        for stage in ('roi', 'refined', 'scored', 'final'):
            vals = np.array([d[stage + '_iou'] for d in data])
            row[stage + '_mean_best_iou'] = float(vals.mean())
            for t in (3, 5, 7):
                row[f'{stage}_coverage_0{t}'] = float((vals >= t/10).mean())
        row['mean_same_roi_delta'] = float(np.mean([d['same_roi_after']-d['roi_iou'] for d in data]))
        row['refine_up70'] = sum(d['roi_iou'] < .7 <= d['refined_iou'] for d in data)
        row['refine_down70'] = sum(d['refined_iou'] < .7 <= d['roi_iou'] for d in data)
        reasons = Counter(d['reason'] for d in data)
        for reason in ('weak_or_no_roi', 'localization', 'low_score', 'nms', 'assignment'):
            row[reason] = reasons[reason]
        out.append(row)
    return out


def diagnose(folder, stages, infos, iou=gpu_iou):
    rows, dets, fps = [], defaultdict(list), {}
    for s, info in zip(stages, infos):
        frame, predictions = frame_rows(s, info['annos'], iou)
        rows.extend(frame)
        fp = []
        for dist, score, hit, box in predictions:
            dets['all', 'Car'].append((score, hit))
            dets['distance', dist].append((score, hit))
            if not hit:
                fp.append(box)
        if fp:
            fps[s['frame_id']] = np.array(fp)
    table = grouped(rows, dets)
    write_csv(folder/'cars.csv', rows)
    write_csv(folder/'groups.csv', table)
    return table[0], rows, fps


def compare(folder, name, base, current, iou=gpu_iou):
    old, old_fp = base
    new, new_fp = current
    if len(old) != len(new):
        raise ValueError('Unequal GT lists')
    changes = []
    for a, b in zip(old, new):
        if (a['frame_id'], a['gt_index']) != (b['frame_id'], b['gt_index']):
            raise ValueError('GT alignment failed')
        changes.append(dict(frame_id=b['frame_id'], gt_index=b['gt_index'], distance=b['distance'],
                            support=b['support'], occlusion=b['occlusion'],
                            old_reason=a['reason'], new_reason=b['reason'],
                            old_iou=a['final_iou'], new_iou=b['final_iou'],
                            rescued=int(b['hit'] > a['hit']), lost=int(b['hit'] < a['hit']),
                            up70=int(a['final_iou'] < .7 <= b['final_iou']),
                            down70=int(b['final_iou'] < .7 <= a['final_iou'])))
    write_csv(folder/f'vs_{name}.csv', changes)
    common = 0
    for fid in sorted(old_fp.keys() & new_fp.keys()):
        overlap = iou(new_fp[fid], old_fp[fid])
        common += len(assign(overlap, overlap.max(1), .5))
    return dict(new_fp=sum(map(len, new_fp.values()))-common,
                removed_fp=sum(map(len, old_fp.values()))-common,
                **{k: sum(x[k] for x in changes) for k in ('rescued', 'lost', 'up70', 'down70')})
