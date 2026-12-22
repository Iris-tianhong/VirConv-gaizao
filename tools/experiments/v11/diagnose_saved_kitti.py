"""Diagnose saved KITTI Car detections without training or model inference."""

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).absolute().parents[3]))
from tools.experiments.v11.diagnose_p3a_bev_3d_gap import (
    annotations_to_lidar, car_predictions, iou_matrices, load_predictions,
    normalized_names,
)


def match_iou(iou, threshold):
    """Maximize summed valid 3D IoU, allowing unmatched rows/columns."""
    if not iou.size:
        return {}
    quality = np.where(iou >= threshold, iou, 0.0)
    predictions, targets = linear_sum_assignment(-quality)
    return {int(g): int(p) for p, g in zip(predictions, targets)
            if quality[p, g] > 0}


def count_points(points, boxes):
    counts = []
    for box in boxes:
        relative = points[:, :3] - box[:3]
        cosine, sine = np.cos(box[6]), np.sin(box[6])
        local_x = relative[:, 0] * cosine + relative[:, 1] * sine
        local_y = -relative[:, 0] * sine + relative[:, 1] * cosine
        inside = ((np.abs(local_x) <= box[3] / 2) &
                  (np.abs(local_y) <= box[4] / 2) &
                  (np.abs(relative[:, 2]) <= box[5] / 2))
        counts.append(int(inside.sum()))
    return counts


def write_csv(path, rows):
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, model, group, match_threshold):
    selected = [r for r in rows if r['match_threshold'] == match_threshold]
    matched = [r for r in selected if r['matched']]
    count = len(selected)
    result = dict(model=model, group=group, match_threshold=match_threshold,
                  gt_count=count, matched_count=len(matched),
                  unmatched_gt_count=count - len(matched))
    point_counts = [r['real_points'] for r in selected if r['real_points'] != '']
    result['real_points_mean'] = float(np.mean(point_counts)) if point_counts else float('nan')
    for threshold in (0.3, 0.5, 0.7):
        result['coverage_recall_%.1f' % threshold] = (
            sum(r['best_iou3d'] >= threshold for r in selected) / count
            if count else float('nan'))
    result['best_iou3d_mean_all_gt'] = (
        float(np.mean([r['best_iou3d'] for r in selected])) if count else float('nan'))
    for metric in ('iou3d', 'bev_iou', 'abs_camera_x', 'abs_camera_y',
                   'abs_camera_depth', 'abs_l', 'abs_w', 'abs_h', 'abs_yaw_deg'):
        values = [r[metric] for r in matched]
        for suffix, percentile in (('mean', None), ('median', 50), ('p90', 90)):
            result[metric + '_' + suffix] = (
                float(np.mean(values) if percentile is None else np.percentile(values, percentile))
                if values else float('nan'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kitti-root', type=Path, required=True)
    parser.add_argument('--result', action='append', required=True, help='NAME=/path/result.pkl')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--count-real-points', action='store_true',
                        help='Read raw training/velodyne/*.bin, never fused/virtual points')
    parser.add_argument('--official-ap', action='store_true', help='Re-evaluate saved results with repository KITTI evaluator')
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('Choose a new output directory: %s' % args.output_dir)
    with (args.kitti_root / 'kitti_infos_val.pkl').open('rb') as stream:
        infos = pickle.load(stream)
    paths = {}
    for value in args.result:
        name, path = value.split('=', 1)
        if not name or name in paths:
            raise ValueError('Result names must be nonempty and unique')
        paths[name] = Path(path)
    predictions = {name: load_predictions(path, infos) for name, path in paths.items()}
    from pcdet.utils.calibration_kitti import Calibration

    all_rows, unmatched_predictions = [], []
    for index, info in enumerate(infos):
        frame = str(info['point_cloud']['lidar_idx'])
        calibration = Calibration(args.kitti_root / 'training' / 'calib' / (frame + '.txt'))
        annotation = info['annos']
        names = normalized_names(annotation['name'])
        difficulty = np.asarray(annotation['difficulty'])
        mask = (names == 'Car') & (difficulty >= 0) & (difficulty <= 2)
        gt = annotations_to_lidar(annotation, calibration, mask=mask)
        gt_indices = np.flatnonzero(mask)
        counts = [''] * len(gt)
        if args.count_real_points:
            raw = np.fromfile(str(args.kitti_root / 'training' / 'velodyne' / (frame + '.bin')),
                              dtype=np.float32)
            if raw.size % 4:
                raise ValueError('Raw KITTI point cloud must have four float32 columns: ' + frame)
            counts = count_points(raw.reshape(-1, 4), gt)
        gt_camera = calibration.lidar_to_rect(gt[:, :3])
        for model, detections in predictions.items():
            pred, scores = car_predictions(detections[index], calibration)
            bev, iou = iou_matrices(pred, gt)
            best = iou.max(axis=0) if len(pred) else np.zeros(len(gt))
            pred_camera = calibration.lidar_to_rect(pred[:, :3])
            for threshold in (0.3, 0.7):
                matches = match_iou(iou, threshold)
                used = set(matches.values())
                for p in range(len(pred)):
                    if p not in used:
                        unmatched_predictions.append(dict(model=model, frame_id=frame,
                            match_threshold=threshold, prediction_car_index=p,
                            score=float(scores[p]), best_iou_to_eligible_car=float(iou[p].max()) if len(gt) else 0.0))
                for g, box in enumerate(gt):
                    row = dict(model=model, frame_id=frame, gt_annotation_index=int(gt_indices[g]),
                               difficulty=int(difficulty[mask][g]),
                               distance_m=float(np.linalg.norm(box[:3])), real_points=counts[g],
                               match_threshold=threshold, matched=g in matches,
                               best_iou3d=float(best[g]), prediction_car_index='', score='',
                               iou3d='', bev_iou='', abs_camera_x='', abs_camera_y='',
                               abs_camera_depth='', abs_l='', abs_w='', abs_h='', abs_yaw_deg='')
                    if g in matches:
                        p = matches[g]
                        position = np.abs(pred_camera[p] - gt_camera[g])
                        size = np.abs(pred[p, 3:6] - box[3:6])
                        angle = pred[p, 6] - box[6]
                        row.update(prediction_car_index=p, score=float(scores[p]),
                                   iou3d=float(iou[p, g]), bev_iou=float(bev[p, g]),
                                   abs_camera_x=float(position[0]), abs_camera_y=float(position[1]),
                                   abs_camera_depth=float(position[2]), abs_l=float(size[0]),
                                   abs_w=float(size[1]), abs_h=float(size[2]),
                                   abs_yaw_deg=float(np.degrees(abs(np.arctan2(np.sin(angle), np.cos(angle))))))
                    all_rows.append(row)
        if (index + 1) % 100 == 0:
            print('Processed %d/%d frames' % (index + 1, len(infos)), flush=True)

    overall, distance, support = [], [], []
    for model in paths:
        rows = [r for r in all_rows if r['model'] == model]
        for threshold in (0.3, 0.7):
            overall.append(summarize(rows, model, 'all_eligible_car', threshold))
            for difficulty, label in enumerate(('easy', 'moderate', 'hard')):
                overall.append(summarize([r for r in rows if r['difficulty'] <= difficulty],
                                         model, label + '_inclusive', threshold))
            for name, lo, hi in (('0-20m', 0, 20), ('20-30m', 20, 30),
                                 ('30-40m', 30, 40), ('40-50m', 40, 50), ('50m+', 50, float('inf'))):
                distance.append(summarize([r for r in rows if lo <= r['distance_m'] < hi], model, name, threshold))
            if args.count_real_points:
                for name, lo, hi in (('0', 0, 1), ('1-4', 1, 5), ('5-9', 5, 10),
                                     ('10-19', 10, 20), ('20+', 20, float('inf'))):
                    support.append(summarize([r for r in rows if lo <= r['real_points'] < hi], model, name, threshold))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    for filename, rows in (('overall_metrics.csv', overall), ('distance_error.csv', distance),
                           ('per_gt.csv', all_rows), ('unmatched_predictions.csv', unmatched_predictions)):
        write_csv(args.output_dir / filename, rows)
    if args.count_real_points:
        write_csv(args.output_dir / 'point_support.csv', support)
    metadata = dict(frames=len(infos), results={k: str(v.absolute()) for k, v in paths.items()},
                    kitti_root=str(args.kitti_root.absolute()), count_real_points=args.count_real_points,
                    gt_policy='Car with KITTI difficulty 0/1/2; no extra point-cloud-range filter',
                    distance='Euclidean 3D GT center distance in LiDAR coordinates',
                    matching='Maximum sum of 3D IoU, independently thresholded at 0.3 and 0.7',
                    coverage_recall='Per-GT any final prediction overlap; not one-to-one or official KITTI recall',
                    errors='Matched pairs only; camera center coordinates in meters; yaw in degrees',
                    unmatched_predictions='Unassigned to eligible Car; NOT official false positives (Van/DontCare not handled)')
    (args.output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    (args.output_dir / 'diagnosis_report.md').write_text(
        '# Saved KITTI diagnosis\n\n' +
        '\n'.join('- %s: %s' % (key, value) for key, value in metadata.items()) +
        '\n\nCompare distance_error.csv and point_support.csv across models. '
        'Errors describe matched pairs only; always inspect GT and unmatched counts. '
        'These observations do not establish virtual-point reliability or causality. '
        'Initial proposals are absent from saved final detections.\n', encoding='utf-8')
    if args.official_ap:
        from pcdet.datasets.kitti.kitti_object_eval_python.eval import get_official_eval_result
        gt_annotations = [info['annos'] for info in infos]
        for index, (model, detections) in enumerate(predictions.items()):
            result, _ = get_official_eval_result(gt_annotations, detections, ['Car'])
            (args.output_dir / ('official_ap_%02d.txt' % index)).write_text(
                model + '\n' + result, encoding='utf-8')
    print('Saved diagnosis to %s' % args.output_dir.absolute())


if __name__ == '__main__':
    main()
