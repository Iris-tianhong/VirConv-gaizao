"""Diagnose fixed epoch-60 predictions against common KITTI GT; no model inference."""

import argparse
import csv
import hashlib
import json
import math
import pickle
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .compare_s0_screening import compare
from .export_g1a import digest, write_json

DIFFICULTIES = ('easy', 'moderate', 'hard')
RANGES = [('overall', 0., np.inf), ('0_20', 0., 20.), ('20_40', 20., 40.),
          ('40_60', 40., 60.), ('60plus', 60., np.inf), ('40plus', 40., np.inf)]
ERRORS = ('camera_x_m', 'camera_y_center_m', 'camera_z_m',
          'length_m', 'height_m', 'width_m', 'yaw_deg')
PAIRS = [('B', 'A'), ('C', 'A'), ('D', 'A'), ('C', 'B'), ('D', 'B')]
SCORES = (0., .5, .7, .9)


def describe(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(n=0, mean=None, median=None, p90=None)
    if not np.isfinite(values).all():
        raise ValueError('nonfinite diagnostic values')
    return dict(n=len(values), mean=float(values.mean()), median=float(np.median(values)),
                p90=float(np.percentile(values, 90)))


def geometry_match(overlaps):
    """Rows=predictions, columns=eligible GT. Strict > thresholds like KITTI.

    Lexicographic assignment: maximize #IoU>.7, then #IoU>.5, then sum IoU.
    This produces a single nested strict/loose assignment, independent of scores.
    It is a diagnostic, not KITTI's GT-ordered AP matching or unconstrained .5 recall.
    """
    overlaps = np.asarray(overlaps, dtype=float)
    if overlaps.ndim != 2 or not np.isfinite(overlaps).all():
        raise ValueError('expected finite 2D IoU matrix')
    if (overlaps < -1e-6).any() or (overlaps > 1.0001).any():
        raise ValueError('invalid IoU outside [0,1]')
    assignment = np.full(overlaps.shape[1], -1, dtype=int)
    if not all(overlaps.shape):
        return assignment
    overlaps = np.clip(overlaps, 0., 1.)
    scale = min(overlaps.shape) + 1.
    reward = ((overlaps > .7)*scale**2 + (overlaps > .5)*scale +
              np.where(overlaps > .5, overlaps, 0.))
    det, gt = linear_sum_assignment(-reward)
    keep = overlaps[det, gt] > .5
    assignment[gt[keep]] = det[keep]
    return assignment


def box_errors(ground, detection, g, d):
    """KITTI camera locations are bottom centers; dimensions are length,height,width."""
    gd, dd = np.asarray(ground['dimensions'][g]), np.asarray(detection['dimensions'][d])
    delta = np.asarray(detection['location'][d], float) - ground['location'][g]
    delta[1] -= (dd[1]-gd[1])/2.
    yaw = (float(detection['rotation_y'][d]-ground['rotation_y'][g])+np.pi) % (2*np.pi)-np.pi
    return dict(zip(ERRORS, [float(x) for x in list(delta)+list(dd-gd)+[math.degrees(yaw)]]))


def frame_rows(frame, ground, detection, distance, overlaps, ignored_gt, ignored_dt, difficulty):
    eligible = np.flatnonzero(np.asarray(ignored_gt) == 0)
    candidates = np.flatnonzero((np.asarray(ignored_dt) == 0) & (np.asarray(detection['name'], dtype=str) == 'Car'))
    matrix = overlaps[np.ix_(candidates, eligible)]
    match = geometry_match(matrix)
    rows = []
    for j, g in enumerate(eligible):
        local = match[j]
        d = int(candidates[local]) if local >= 0 else -1
        iou = float(matrix[local, j]) if local >= 0 else None
        # A local ranking warning only: a loose box outranks a strict box for this GT.
        # Restrict candidates to those whose best eligible GT is this object.
        own = np.argmax(matrix, axis=1) == j if len(candidates) else np.zeros(0, dtype=bool)
        strict_scores = detection['score'][candidates[own & (matrix[:, j] > .7)]]
        loose_scores = detection['score'][candidates[own & (matrix[:, j] > .5) & (matrix[:, j] <= .7)]]
        row = dict(frame_id=frame, gt_index=int(g), difficulty=difficulty,
                   gt_range_m=float(distance[g]), gt_occluded=int(ground['occluded'][g]),
                   gt_truncated=float(ground['truncated'][g]),
                   gt_bbox_height_px=float(ground['bbox'][g, 3]-ground['bbox'][g, 1]),
                   state='strict_07' if iou is not None and iou > .7 else
                         'loose_only_05' if d >= 0 else 'unmatched_05',
                   prediction_index=d, iou_3d=iou,
                   best_candidate_iou=float(matrix[:, j].max()) if len(candidates) else 0.,
                   score=float(detection['score'][d]) if d >= 0 else None,
                   ranking_opportunity=bool(len(strict_scores) and len(loose_scores)),
                   higher_score_loose_than_strict=bool(len(strict_scores) and len(loose_scores) and
                                                       loose_scores.max() > strict_scores.max()))
        row.update(box_errors(ground, detection, g, d) if d >= 0 else dict.fromkeys(ERRORS))
        rows.append(row)
    return rows


def aggregate(rows):
    counts = {state: sum(r['state'] == state for r in rows)
              for state in ('strict_07', 'loose_only_05', 'unmatched_05')}
    matched = [r for r in rows if r['prediction_index'] >= 0]
    return dict(gt_count=len(rows), counts=counts,
                strict_coverage=counts['strict_07']/float(len(rows)) if rows else None,
                loose_coverage=len(matched)/float(len(rows)) if rows else None,
                abs_error_on_own_loose_matches={k: describe([abs(r[k]) for r in matched]) for k in ERRORS},
                score_by_state={s: describe([r['score'] for r in rows if r['state'] == s])
                                for s in ('strict_07', 'loose_only_05')},
                ranking_opportunities=sum(r['ranking_opportunity'] for r in rows),
                ranking_inversions=sum(r['higher_score_loose_than_strict'] for r in rows))


def paired(target, reference):
    key = lambda r: (r['frame_id'], r['gt_index'])
    a, b = {key(r): r for r in target}, {key(r): r for r in reference}
    if a.keys() != b.keys():
        raise ValueError('paired GT populations differ')
    common = [k for k in sorted(a) if a[k]['prediction_index'] >= 0 and b[k]['prediction_index'] >= 0]
    transitions = {}
    for k in a:
        name = b[k]['state']+' -> '+a[k]['state']
        transitions[name] = transitions.get(name, 0)+1
    return dict(gt_count=len(a), common_loose_matches=len(common), transitions_reference_to_target=transitions,
                common_loose_errors={field: dict(
                    reference_abs=describe([abs(b[k][field]) for k in common]),
                    target_abs=describe([abs(a[k][field]) for k in common]),
                    delta_abs_target_minus_reference=describe([abs(a[k][field])-abs(b[k][field]) for k in common]))
                    for field in ERRORS})


def summarize(rows):
    result = dict(models={}, paired={})
    for difficulty in DIFFICULTIES:
        result['models'][difficulty], result['paired'][difficulty] = {}, {}
        for name, lower, upper in RANGES:
            groups = {v: [r for r in rows if r['variant'] == v and r['difficulty'] == difficulty and
                          lower <= r['gt_range_m'] < upper] for v in 'ABCD'}
            result['models'][difficulty][name] = {v: aggregate(group) for v, group in groups.items()}
            result['paired'][difficulty][name] = {a+'-'+b: paired(groups[a], groups[b]) for a, b in PAIRS}
    return result


def validate_annotation(anno, frame, prediction=False):
    n = len(anno['name'])
    for name, shape in [('bbox', (n, 4)), ('dimensions', (n, 3)), ('location', (n, 3)),
                        ('rotation_y', (n,)), ('alpha', (n,))]:
        if np.asarray(anno[name]).shape != shape:
            raise ValueError('{}: invalid {}'.format(frame, name))
    names = np.asarray(anno['name'], dtype=str)
    selected = np.isin(names, ['Car'] if prediction else ['Car', 'Van'])
    for name in ('bbox', 'dimensions', 'location', 'rotation_y', 'alpha'):
        if not np.isfinite(anno[name][selected]).all():
            raise ValueError('{}: nonfinite {}'.format(frame, name))
    if (anno['dimensions'][selected] <= 0).any():
        raise ValueError(frame+': nonpositive dimensions')
    if prediction:
        if not (names == 'Car').all():
            raise ValueError(frame+': this frozen screening expects Car-only predictions')
        if np.asarray(anno['score']).shape != (n,) or not np.isfinite(anno['score']).all():
            raise ValueError(frame+': invalid scores')
        if ((anno['score'] < 0) | (anno['score'] > 1)).any():
            raise ValueError(frame+': scores must be probabilities in [0,1]')
    else:
        for name in ('occluded', 'truncated'):
            if np.asarray(anno[name]).shape != (n,) or not np.isfinite(anno[name][selected]).all():
                raise ValueError(frame+': invalid '+name)


def load_inputs(directories, data_root):
    _, runs = compare(directories)  # Same fixed-epoch pairing checks as the main comparison.
    by_variant = {json.loads((p/'protocol.json').read_text(encoding='utf-8'))['variant']: p for p in directories}
    protocol = runs['A'][0]
    info_files = protocol['effective_config']['DATA_CONFIG']['INFO_PATH']['test']
    if set(info_files) != set(protocol['validation_info_sha256']):
        raise ValueError('validation info provenance differs from configuration')
    infos = []
    for relative in info_files:
        if digest(data_root/relative) != protocol['validation_info_sha256'][relative]:
            raise ValueError('validation GT info checksum differs: '+relative)
        with (data_root/relative).open('rb') as handle:
            infos.extend(pickle.load(handle))
    frames = [str(info['point_cloud']['lidar_idx']) for info in infos]
    if len(frames) != protocol['validation_frames'] or len(set(frames)) != len(frames):
        raise ValueError('validation frame count/uniqueness differs')
    predictions, provenance = {}, {}
    for variant in 'ABCD':
        folder = by_variant[variant]
        path = folder/'eval/epoch_60/predictions.pkl'
        with path.open('rb') as handle:
            predictions[variant] = pickle.load(handle)
        if [str(a['frame_id']) for a in predictions[variant]] != frames:
            raise ValueError(variant+': prediction frame order/coverage differs from GT')
        for frame, anno in zip(frames, predictions[variant]):
            validate_annotation(anno, frame, prediction=True)
        provenance[variant] = dict(run_dir=str(folder), predictions_sha256=digest(path),
                                  protocol_sha256=digest(folder/'protocol.json'))
    for frame, info in zip(frames, infos):
        validate_annotation(info['annos'], frame)
    return infos, predictions, protocol, provenance


def camera_boxes(anno, indices):
    return np.column_stack([anno['location'][indices], anno['dimensions'][indices], anno['rotation_y'][indices]])


def native_counts(official, ground, detection, overlaps, ignored_gt, ignored_dt, dc):
    gt_data = np.column_stack([ground['bbox'], ground['alpha']])
    dt_data = np.column_stack([detection['bbox'], detection['alpha'], detection['score']])
    result = {}
    for threshold in (.5, .7):
        for score in SCORES:
            value = official.compute_statistics_jit(overlaps, gt_data, dt_data,
                np.asarray(ignored_gt), np.asarray(ignored_dt), np.asarray(dc, dtype=float).reshape(-1, 4),
                metric=2, min_overlap=threshold, thresh=score, compute_fp=True, compute_aos=False)
            result[(threshold, score)] = np.asarray(value[:3], dtype=np.int64)
    return result


def render_report(summary):
    lines = ['# S0 saved-prediction diagnosis', '',
             'Status: '+summary['status']+'. Fixed epoch 60; no training/inference or checkpoint selection.', '',
             'Geometry matching maximizes strict (>0.7) match count, then loose (>0.5) count, then IoU.',
             'These counts are diagnostics, not official AP. Ranges use GT LiDAR center distance.', '',
             '| Range | Model | Moderate GT | Strict | Loose-only | Unmatched |',
             '|---|---|---:|---:|---:|---:|']
    for name, _, _ in RANGES:
        for v in 'ABCD':
            a = summary['models']['moderate'][name][v]
            c = a['counts']
            lines.append('| {} | {} | {} | {} | {} | {} |'.format(name, v, a['gt_count'],
                         c['strict_07'], c['loose_only_05'], c['unmatched_05']))
    lines += ['', '## Paired errors on identical GT (matched >0.5 in both models)', '',
              'Positive delta means worse absolute error in target; missing matches remain in transition counts.', '',
              '| Range | Contrast | Common GT | dx m | dy center m | dz m | length m | height m | width m | yaw deg |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ('overall', '20_40', '40_60'):
        for a, b in PAIRS:
            value = summary['paired']['moderate'][name][a+'-'+b]
            changes = [value['common_loose_errors'][k]['delta_abs_target_minus_reference']['mean'] for k in ERRORS]
            lines.append('| {} | {} | {} | {} |'.format(name, a+'-'+b, value['common_loose_matches'],
                         ' | '.join('NA' if v is None else '{:+.5f}'.format(v) for v in changes)))
    lines += ['', '## Native KITTI Moderate 3D statistics on exported boxes', '',
              '| Model | IoU threshold | Score threshold | TP | FP | FN | Precision | Recall |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in summary['native_score_sweep']:
        if row['difficulty'] == 'moderate':
            lines.append('| {variant} | {iou_threshold} | {score_threshold} | {tp} | {fp} | {fn} | {p} | {r} |'.format(
                p='NA' if row['precision'] is None else '{:.5f}'.format(row['precision']),
                r='NA' if row['recall'] is None else '{:.5f}'.format(row['recall']), **row))
    lines += ['', '## Interpretation limits', ''] + ['- '+s for s in summary['limitations']]
    return '\n'.join(lines)+'\n'


def run(args):
    if args.max_frames is not None and args.max_frames <= 0:
        raise ValueError('--max-frames must be positive')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('use a fresh output directory; original runs are never modified')
    infos, predictions, protocol, provenance = load_inputs(args.runs, args.data_root)
    # Only evaluator/calibration are needed; no dataset processing, checkpoint, or detector.
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as official
    from pcdet.utils.calibration_kitti import Calibration
    limit = len(infos) if args.max_frames is None else min(args.max_frames, len(infos))
    rows, counters, calib_hash = [], {}, hashlib.sha256()
    split = protocol['effective_config']['DATA_CONFIG']['DATA_SPLIT']['test']
    split_dir = args.data_root/('testing' if split == 'test' else 'training')
    for index, info in enumerate(infos[:limit]):
        frame, gt = str(info['point_cloud']['lidar_idx']), info['annos']
        path = split_dir/'calib'/(frame+'.txt')
        calib_hash.update(frame.encode('ascii')+path.read_bytes())
        calib = Calibration(str(path))
        # Transform bottom center to LiDAR, then lift by h/2 as native box_utils does.
        centers = calib.rect_to_lidar(np.asarray(gt['location']).copy())
        centers[:, 2] += np.asarray(gt['dimensions'])[:, 1]/2.
        distance = np.linalg.norm(centers, axis=1)
        g_ids = np.flatnonzero(np.isin(np.asarray(gt['name'], dtype=str), ['Car', 'Van']))
        # One native CUDA IoU invocation per frame for all four groups combined.
        ds = {v: np.flatnonzero(np.asarray(predictions[v][index]['name'], dtype=str) == 'Car') for v in 'ABCD'}
        boxes = np.concatenate([camera_boxes(predictions[v][index], ds[v]) for v in 'ABCD'], axis=0)
        overlap = official.d3_box_overlap(boxes, camera_boxes(gt, g_ids)) if len(boxes) and len(g_ids) else np.zeros((len(boxes), len(g_ids)))
        if not np.isfinite(overlap).all():
            raise ValueError(frame+': nonfinite native 3D IoU')
        offset = 0
        for v in 'ABCD':
            dt = predictions[v][index]
            matrix = np.zeros((len(dt['name']), len(gt['name'])), dtype=np.float64)
            matrix[np.ix_(ds[v], g_ids)] = overlap[offset:offset+len(ds[v])]
            offset += len(ds[v])
            for difficulty, label in enumerate(DIFFICULTIES):
                _, ig, idt, dc = official.clean_data(gt, dt, 0, difficulty)
                current = frame_rows(frame, gt, dt, distance, matrix, ig, idt, label)
                for row in current:
                    row['variant'] = v
                rows.extend(current)
                for (iou, score), count in native_counts(official, gt, dt, matrix, ig, idt, dc).items():
                    key = (v, label, iou, score)
                    counters[key] = counters.get(key, np.zeros(3, dtype=np.int64))+count
        if (index+1) % 100 == 0 or index+1 == limit:
            print('[{}/{}] common-GT error analysis'.format(index+1, limit), flush=True)
    result = summarize(rows)
    result['native_score_sweep'] = []
    for (v, difficulty, iou, score), count in sorted(counters.items()):
        tp, fp, fn = [int(x) for x in count]
        result['native_score_sweep'].append(dict(variant=v, difficulty=difficulty, iou_threshold=iou,
            score_threshold=score, tp=tp, fp=fp, fn=fn,
            precision=tp/float(tp+fp) if tp+fp else None, recall=tp/float(tp+fn) if tp+fn else None))
    result.update(stage='S0 prediction diagnosis', status='COMPLETE' if limit == len(infos) else 'PARTIAL',
                  evaluated_frames=limit, validation_frames=len(infos))
    result['limitations'] = [
        'Single seed; this is error diagnosis, not a causal intervention or significance test.',
        'Geometry assignment is score-independent and prioritizes strict matches; it is not KITTI AP matching or maximum unconstrained IoU>0.5 recall.',
        'Native score sweep uses project compute_statistics_jit metric=2, including native ignored-GT/detection rules. DontCare suppression is applied only for 2D in that implementation.',
        'Scores below the original export filter and candidates removed by NMS cannot be recovered. Score=0 uses all exported boxes, not all original model proposals.',
        'Easy/Moderate/Hard GT populations overlap; do not sum them. Geometry ranges are assigned by GT center; 60m+ contains very few eligible GT.',
        'Paired errors use identical GT matched in both models; always read unmatched/transition counts with errors. Missing matches are not zero errors.',
        'Native score sweep is overall only. Ranking inversions are local candidate warnings, not proof of a global AP or NMS cause.',
        'Camera x/y/z errors are signed left-right/vertical/forward components; y uses geometric center, not KITTI bottom center. Yaw is wrapped to [-180,180) degrees.',
        'No automatic model/score-threshold selection; official fixed-epoch AP remains unchanged.']
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/'gt_errors.csv').open('w', newline='', encoding='utf-8') as handle:
        fields = list(rows[0]) if rows else ['frame_id', 'gt_index', 'variant', 'difficulty']
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    # Examples retain shared GT keys and explicit statuses, including lost detections.
    examples = {}
    moderate = {(r['variant'], r['frame_id'], r['gt_index']): r for r in rows if r['difficulty'] == 'moderate'}
    for a, b in PAIRS:
        candidates = []
        for (v, frame, g), target in moderate.items():
            if v != a or target['gt_range_m'] < 20:
                continue
            reference = moderate[(b, frame, g)]
            if reference['state'] == 'strict_07' and target['state'] != 'strict_07':
                candidates.append(dict(frame_id=frame, gt_index=g, reference=reference, target=target))
        examples[a+'-'+b] = sorted(candidates, key=lambda r: (r['target']['best_candidate_iou'], r['frame_id'], r['gt_index']))[:30]
    write_json(args.output_dir/'regression_examples.json', examples)
    write_json(args.output_dir/'summary.json', result)
    write_json(args.output_dir/'protocol.json', dict(
        epoch=60, inputs=provenance, validation_info_sha256=protocol['validation_info_sha256'],
        calibration_files_combined_sha256=calib_hash.hexdigest(), frames_analyzed=limit,
        source_sha256={str(Path(__file__)): digest(Path(__file__)),
                       str(Path(official.__file__)): digest(Path(official.__file__))},
        geometry_matching='maximum strict count >0.7, then loose count >0.5, then IoU; one-to-one; scores unused',
        score_thresholds=SCORES, training_or_inference_run=False))
    (args.output_dir/'report.md').write_text(render_report(result), encoding='utf-8')
    print(result['status']+': '+str(args.output_dir/'report.md'), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs=4, type=Path, required=True, help='completed A/B/C/D run directories')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--max-frames', type=int, help='optional partial smoke; output is marked PARTIAL')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
