"""Prepare a disjoint axle audit and evaluate a fixed lateral correction rule."""
import argparse
import hashlib
import json
import pickle
import random
from pathlib import Path

import numpy as np
from PIL import Image

from .contact_axle import axle_y
from .contact_pilot import camera_matrix, write_csv
from .oracle import areas


RULE = dict(max_wheel_disagreement_m=.20, max_axle_hypothesis_gap_m=.15,
            min_agreed_shift_m=.02, fraction=.5, max_shift_m=.15)


def bev_iou(a, b):
    overlap = areas(a, b)
    union = np.prod(a[:, 3:5], axis=1)[:, None]+np.prod(b[:, 3:5], axis=1)[None, :]-overlap
    return overlap/np.maximum(union, 1e-12)


def highest_far_prediction(annotation):
    boxes = np.asarray(annotation['boxes_lidar'], dtype=float)
    scores = np.asarray(annotation['score'], dtype=float)
    rect = np.asarray(annotation['bbox'], dtype=float)
    ids = np.flatnonzero((annotation['name'] == 'Car') & (scores >= .4) &
                         np.isfinite(boxes).all(1) & (boxes[:, 3:6] > 0).all(1) &
                         np.isfinite(rect).all(1) & (rect[:, 2:] > rect[:, :2]).all(1))
    order = ids[np.argsort(-scores[ids], kind='mergesort')]
    higher = []
    for index in order:
        if higher and (bev_iou(boxes[index:index+1], boxes[higher])[0] >= .5).any():
            continue
        if 50 <= boxes[index, 0] < 70.4:
            return int(index)
        higher.append(index)
    return None


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def prepare(args):
    pilot_bytes = args.pilot.read_bytes()
    pilot = json.loads(pilot_bytes)
    excluded = {s['frame'] for s in pilot['samples']}
    predictions = Path(pilot['prediction_path'])
    data = predictions.read_bytes()
    if hashlib.sha256(data).hexdigest() != pilot['prediction_sha256']:
        raise ValueError('Prediction file changed since pilot')
    images = Path(pilot['image_directory'])
    pool = []
    for anno in pickle.loads(data):
        frame = str(anno['frame_id'])
        if frame in excluded or not (images/(frame+'.png')).is_file():
            continue
        if not np.any((anno['boxes_lidar'][:, 0] >= 50) & (anno['boxes_lidar'][:, 0] < 70.4)):
            continue
        pi = highest_far_prediction(anno)
        if pi is not None:
            pool.append(dict(frame=frame, prediction_index=pi, annotation=None,
                             box_lidar=list(map(float, anno['boxes_lidar'][pi])),
                             bbox=list(map(float, anno['bbox'][pi])), score=float(anno['score'][pi])))
    if len(pool) < args.count:
        raise ValueError('Too few new frames with eligible predictions')
    cases = random.Random(args.seed).sample(sorted(pool, key=lambda r: r['frame']), args.count)
    manifest = dict(version=1, annotation_mode='axle', prediction_path=str(predictions),
                    prediction_sha256=pilot['prediction_sha256'], image_directory=str(images),
                    pilot_annotation_sha256=hashlib.sha256(pilot_bytes).hexdigest(),
                    sampling=dict(seed=args.seed, requested=args.count, eligible_frames=len(pool),
                                  excluded_pilot_frames=sorted(excluded), one_car_per_frame=True,
                                  x_min=50, x_max_exclusive=70.4, min_score=.4,
                                  dedup_bev_iou=.5, pick='highest score after BEV suppression'),
                    correction_rule=RULE, samples=cases)
    write_json(args.out, manifest)
    print('New vehicles: {}, new-frame pool: {}, excluded pilot frames: {}'.format(len(cases), len(pool), len(excluded)))


def corrections(matrix, box, axle, points):
    hypotheses = {side: axle_y(matrix, box, side, points) for side in ('front', 'rear')}
    estimates = np.array([value[0] for value in hypotheses.values()])
    shifts = estimates-box[1]
    direct = hypotheses[axle][0] if axle in hypotheses else float(estimates.mean())
    spread = max(value[1] for value in hypotheses.values())
    gap = abs(shifts[0]-shifts[1])
    if spread > RULE['max_wheel_disagreement_m']:
        reason = 'wheel_disagreement'
    elif gap > RULE['max_axle_hypothesis_gap_m']:
        reason = 'axle_disagreement'
    elif shifts[0]*shifts[1] <= 0 or np.min(abs(shifts)) < RULE['min_agreed_shift_m']:
        reason = 'no_agreed_shift'
    else:
        reason = 'applied'
    soft = float(box[1])
    if reason == 'applied':
        shift = np.sign(shifts[0])*np.min(abs(shifts))*RULE['fraction']
        soft += float(np.clip(shift, -RULE['max_shift_m'], RULE['max_shift_m']))
    return dict(direct_y_m=float(direct), soft_y_m=soft, reason=reason,
                front_y_m=float(estimates[0]), rear_y_m=float(estimates[1]),
                max_wheel_disagreement_m=spread, axle_gap_m=float(gap))


def evaluate(args):
    raw = args.session.read_bytes()
    session = json.loads(raw)
    if session.get('annotation_mode') != 'axle' or session.get('correction_rule') != RULE:
        raise ValueError('Validation manifest does not carry the frozen axle rule')
    data = Path(session['prediction_path']).read_bytes()
    if hashlib.sha256(data).hexdigest() != session['prediction_sha256']:
        raise ValueError('Validation prediction identity changed')
    annos = {str(a['frame_id']): a for a in pickle.loads(data)}
    cases = session['samples']
    frames = {r['frame'] for r in cases}
    if len(frames) != len(cases) or frames.intersection(session['sampling']['excluded_pilot_frames']):
        raise ValueError('Validation frames overlap or repeat')
    rows = []
    for item in cases:
        fid, pi = item['frame'], item['prediction_index']
        box = np.array(item['box_lidar'])
        if not np.array_equal(box, annos[fid]['boxes_lidar'][pi]):
            raise ValueError('Selected prediction changed: '+fid)
        a = item['annotation'] or dict(status='unfinished', points=[])
        row = dict(frame=fid, prediction_index=pi, status=a['status'], pair=a.get('axle_pair'),
                   base_y_m=float(box[1]), direct_y_m=float(box[1]), soft_y_m=float(box[1]), reason='no_pair')
        if a.get('axle_pair') is not None:
            points = a['points']
            if (a['status'] != 'visible' or a['axle_pair'] not in ('front', 'rear', 'unknown') or
                    len({(p['u'], p['v']) for p in points}) != 2 or len(points) != 2):
                raise ValueError('Invalid axle pair: '+fid)
            with Image.open(Path(session['image_directory'])/(fid+'.png')) as image:
                if any(not (0 <= p['u'] < image.width and 0 <= p['v'] < image.height) for p in points):
                    raise ValueError('Contact outside original image: '+fid)
            matrix = camera_matrix(args.training/'calib'/(fid+'.txt'))
            row.update(corrections(matrix, box, a['axle_pair'], points))
        with np.load(str(args.gt_dir/(fid+'.npz')), allow_pickle=False) as saved:
            gt = saved['gt'].astype(float)
        # Fixed association for the preselected, one-per-frame geometry audit.
        if len(gt):
            iou = bev_iou(box[None], gt)[0]
            gi = int(iou.argmax())
            row.update(best_car_iou=float(iou[gi]), gt_x=float(gt[gi, 0]))
            if iou[gi] >= .5 and 50 <= gt[gi, 0] < 70.4 and abs(gt[gi, 1]) < 40:
                row['gt_index'] = gi
                for mode in ('base', 'direct', 'soft'):
                    row[mode+'_error_m'] = abs(row[mode+'_y_m']-float(gt[gi, 1]))
        rows.append(row)
    comparable = [r for r in rows if 'gt_index' in r]
    metrics = {}
    for mode in ('direct', 'soft'):
        errors = np.array([r[mode+'_error_m']-r['base_error_m'] for r in comparable])
        metrics[mode] = dict(mae_m=float(np.mean([r[mode+'_error_m'] for r in comparable])) if comparable else None,
                             improved=int((errors < -1e-6).sum()), worsened=int((errors > 1e-6).sum()),
                             changed_all=sum(abs(r[mode+'_y_m']-r['base_y_m']) > 1e-6 for r in rows),
                             changed_matched=sum(abs(r[mode+'_y_m']-r['base_y_m']) > 1e-6 for r in comparable))
    finished = sum(r['status'] != 'unfinished' for r in rows)
    summary = dict(status='complete' if finished == len(rows) else 'partial',
                   annotations_sha256=hashlib.sha256(raw).hexdigest(), frozen_rule=RULE,
                   audited_predictions=len(rows), finished=finished, axle_pairs=sum(bool(r['pair']) for r in rows),
                   matched_far_cars=len(comparable), methods=metrics,
                   base_mae_m=float(np.mean([r['base_error_m'] for r in comparable])) if comparable else None)
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out/'vehicles.csv', rows)
    write_json(args.out/'summary.json', summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    prep = sub.add_parser('prepare')
    prep.add_argument('--pilot', type=Path, required=True)
    prep.add_argument('--out', type=Path, required=True)
    prep.add_argument('--count', type=int, default=30)
    prep.add_argument('--seed', type=int, default=667)
    ev = sub.add_parser('evaluate')
    for name in ('session', 'training', 'gt-dir', 'out'):
        ev.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare' and args.count > 0:
        prepare(args)
    elif args.command == 'evaluate':
        evaluate(args)
    else:
        parser.error('Choose prepare with a positive count, or evaluate')


if __name__ == '__main__':
    main()
