"""Audit whether frozen P3A predictions shift toward non-Car road vehicles."""

import argparse
import csv
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

from .diagnose_p3a_bev_3d_gap import (
    annotations_to_lidar, car_predictions, class_mask, normalized_names,
    pair_iou)


VEHICLE_NAMES = ('Car', 'Van', 'Truck', 'Tram', 'Misc')
OUTPUT_CATEGORIES = VEHICLE_NAMES + ('Other_labeled', 'DontCare', 'Background')
DIFFICULTIES = {'all': None, 'easy': 0, 'moderate': 1, 'hard': 2}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kitti_root', type=Path, required=True)
    parser.add_argument('--result', action='append', required=True,
                        help='NAME=/path/to/result.pkl; include B0, RVP and RALL')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--object_bev_iou', type=float, default=0.3)
    parser.add_argument('--dontcare_2d_iou', type=float, default=0.5)
    parser.add_argument('--car_3d_iou', type=float, default=0.7)
    return parser.parse_args()


def parse_named_paths(values):
    result = {}
    for value in values:
        if '=' not in value:
            raise ValueError('--result must use NAME=/path/to/result.pkl')
        name, raw_path = value.split('=', 1)
        if not name or name in result:
            raise ValueError('result names must be non-empty and unique')
        result[name] = Path(raw_path).resolve()
    if 'B0' not in result:
        raise ValueError("one result must be named 'B0'")
    if len(result) < 2:
        raise ValueError('B0 and at least one variant are required')
    return result


def box_iou_2d(box, boxes):
    boxes = np.asarray(boxes, dtype=np.float64)
    if not len(boxes):
        return np.empty(0, dtype=np.float64)
    left = np.maximum(float(box[0]), boxes[:, 0])
    top = np.maximum(float(box[1]), boxes[:, 1])
    right = np.minimum(float(box[2]), boxes[:, 2])
    bottom = np.minimum(float(box[3]), boxes[:, 3])
    intersection = np.maximum(right - left, 0) * np.maximum(bottom - top, 0)
    area_a = max(float(box[2] - box[0]), 0) * max(float(box[3] - box[1]), 0)
    area_b = np.maximum(boxes[:, 2] - boxes[:, 0], 0) * np.maximum(
        boxes[:, 3] - boxes[:, 1], 0)
    return intersection / np.maximum(area_a + area_b - intersection, 1e-12)


def object_ground_truth(info, calibration):
    annotations = info['annos']
    object_mask = np.asarray(annotations['index']).reshape(-1) >= 0
    all_names = normalized_names(
        annotations['name'], expected_count=len(object_mask))
    names = all_names[object_mask]
    boxes = annotations_to_lidar(annotations, calibration, mask=object_mask)
    difficulties = np.asarray(
        annotations['difficulty'], dtype=np.int64).reshape(-1)[object_mask]
    if not (len(names) == len(boxes) == len(difficulties)):
        raise ValueError('KITTI object metadata and gt_boxes_lidar do not align')
    dontcare_mask = class_mask(all_names, 'DontCare')
    dontcare_bbox = np.asarray(
        annotations['bbox'], dtype=np.float64).reshape(-1, 4)[dontcare_mask]
    return names, boxes[:, :7], difficulties, dontcare_bbox


def prediction_category(prediction_box, prediction_bbox, gt_names, gt_boxes,
                        dontcare_bbox, object_threshold, dontcare_threshold):
    best_iou, best_name = 0.0, None
    for name, gt_box in zip(gt_names, gt_boxes):
        bev_iou, _ = pair_iou(prediction_box, gt_box)
        if bev_iou > best_iou:
            best_iou, best_name = bev_iou, str(name)
    if best_name is not None and best_iou >= object_threshold:
        category = best_name if best_name in VEHICLE_NAMES else 'Other_labeled'
        return category, best_iou, 'bev'
    dontcare_iou = box_iou_2d(prediction_bbox, dontcare_bbox)
    best_dontcare = float(dontcare_iou.max()) if len(dontcare_iou) else 0.0
    if best_dontcare >= dontcare_threshold:
        return 'DontCare', best_dontcare, '2d'
    return 'Background', max(best_iou, best_dontcare), 'none'


def max_car_iou_per_gt(annotation, calibration, gt_boxes):
    predictions, _ = car_predictions(annotation, calibration)
    maxima = np.zeros(len(gt_boxes), dtype=np.float64)
    for gt_index, gt_box in enumerate(gt_boxes):
        for prediction in predictions:
            _, iou3d = pair_iou(prediction, gt_box)
            maxima[gt_index] = max(maxima[gt_index], iou3d)
    return maxima


def load_predictions(path, infos):
    with path.open('rb') as stream:
        predictions = pickle.load(stream)
    if len(predictions) != len(infos):
        raise ValueError('%s contains %d frames, expected %d' % (
            path, len(predictions), len(infos)))
    for index, annotation in enumerate(predictions):
        if 'frame_id' not in annotation:
            continue
        actual = str(np.asarray(annotation['frame_id']).reshape(-1)[0])
        expected = str(infos[index]['point_cloud']['lidar_idx'])
        if actual != expected:
            raise ValueError('%s frame alignment failed: %s != %s' % (
                path, actual, expected))
    return predictions


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    result_paths = parse_named_paths(args.result)
    with (args.kitti_root.resolve() / 'kitti_infos_val.pkl').open('rb') as stream:
        infos = pickle.load(stream)
    predictions = {
        name: load_predictions(path, infos) for name, path in result_paths.items()
    }
    from pcdet.utils.calibration_kitti import Calibration
    calibration_dir = args.kitti_root.resolve() / 'training' / 'calib'
    calibrations = [Calibration(calibration_dir / (
        str(info['point_cloud']['lidar_idx']) + '.txt')) for info in infos]
    prediction_rows = []
    car_records = []
    coordinate_audit = {name: [] for name in result_paths}
    coordinate_audit['GT_cached'] = []
    for frame_index, (info, calibration) in enumerate(zip(infos, calibrations)):
        frame_id = str(info['point_cloud']['lidar_idx'])
        gt_names, gt_boxes, difficulties, dontcare_bbox = object_ground_truth(
            info, calibration)
        cached_gt = np.asarray(info['annos'].get('gt_boxes_lidar', []), dtype=np.float64)
        if len(cached_gt) == len(gt_boxes):
            coordinate_audit['GT_cached'].extend(
                np.abs(cached_gt[:, 2] - gt_boxes[:, 2]).tolist())
        car_mask = class_mask(gt_names, 'Car')
        car_boxes = gt_boxes[car_mask]
        car_difficulties = difficulties[car_mask]
        per_variant_car_iou = {
            name: max_car_iou_per_gt(
                annotations[frame_index], calibration, car_boxes)
            for name, annotations in predictions.items()
        }
        for car_index, (box, difficulty) in enumerate(zip(car_boxes, car_difficulties)):
            record = {
                'frame_id': frame_id, 'car_index': car_index,
                'difficulty': int(difficulty),
                'distance_m': float(np.linalg.norm(box[:2])),
            }
            for name, values in per_variant_car_iou.items():
                record[name + '_max_3d_iou'] = float(values[car_index])
                record[name + '_detected'] = bool(values[car_index] >= args.car_3d_iou)
            car_records.append(record)
        for variant, annotations in predictions.items():
            annotation = annotations[frame_index]
            pred_boxes, pred_scores = car_predictions(annotation, calibration)
            pred_count = np.asarray(annotation['location']).reshape(-1, 3).shape[0]
            pred_names = normalized_names(
                annotation['name'], expected_count=pred_count)
            pred_mask = class_mask(pred_names, 'Car')
            cached_pred = np.asarray(
                annotation.get('boxes_lidar', []), dtype=np.float64).reshape(-1, 7)
            if len(cached_pred) == pred_count:
                coordinate_audit[variant].extend(
                    np.abs(cached_pred[pred_mask, 2] - pred_boxes[:, 2]).tolist())
            pred_bboxes = np.asarray(
                annotation['bbox'], dtype=np.float64).reshape(-1, 4)[pred_mask]
            for prediction_index, (box, bbox, score) in enumerate(
                    zip(pred_boxes, pred_bboxes, pred_scores)):
                category, overlap, overlap_type = prediction_category(
                    box, bbox, gt_names, gt_boxes, dontcare_bbox,
                    args.object_bev_iou, args.dontcare_2d_iou)
                prediction_rows.append({
                    'variant': variant, 'frame_id': frame_id,
                    'prediction_index': prediction_index, 'score': float(score),
                    'distance_m': float(np.linalg.norm(box[:2])),
                    'overlap_category': category,
                    'overlap_value': float(overlap), 'overlap_type': overlap_type,
                })
    category_rows = []
    for variant in result_paths:
        selected = [row for row in prediction_rows if row['variant'] == variant]
        counts = Counter(row['overlap_category'] for row in selected)
        total = len(selected)
        for category in OUTPUT_CATEGORIES:
            scores = np.asarray([
                row['score'] for row in selected
                if row['overlap_category'] == category], dtype=np.float64)
            category_rows.append({
                'variant': variant, 'category': category,
                'count': int(counts[category]),
                'fraction_all_car_predictions': (
                    counts[category] / total if total else float('nan')),
                'score_median': float(np.median(scores)) if len(scores) else float('nan'),
                'score_mean': float(np.mean(scores)) if len(scores) else float('nan'),
            })
    transition_rows = []
    baseline = 'B0'
    for variant in result_paths:
        if variant == baseline:
            continue
        for difficulty_name, maximum_difficulty in DIFFICULTIES.items():
            records = [
                row for row in car_records
                if (maximum_difficulty is None
                    or 0 <= row['difficulty'] <= maximum_difficulty)
            ]
            counter = Counter()
            for row in records:
                before = row[baseline + '_detected']
                after = row[variant + '_detected']
                state = ('keep' if before and after else
                         'lost' if before and not after else
                         'rescued' if not before and after else 'missed_both')
                counter[state] += 1
            total = len(records)
            transition_rows.append({
                'variant_vs_b0': variant, 'difficulty': difficulty_name,
                'car_gt_count': total,
                **{state + '_count': int(counter[state])
                   for state in ('keep', 'lost', 'rescued', 'missed_both')},
                **{state + '_rate': counter[state] / total if total else float('nan')
                   for state in ('keep', 'lost', 'rescued', 'missed_both')},
            })
    baseline_tp = [row for row in car_records if row['B0_detected']]
    if len(baseline_tp) < 20:
        raise RuntimeError(
            '3D IoU sanity check failed: B0 has only %d Car GT with IoU >= %.2f'
            % (len(baseline_tp), args.car_3d_iou))
    sanity_rows = baseline_tp[:20]
    coordinate_summary = {
        name: {
            'count': len(values),
            'abs_z_difference_median': float(np.median(values)) if values else float('nan'),
            'abs_z_difference_max': float(np.max(values)) if values else float('nan'),
        }
        for name, values in coordinate_audit.items()
    }
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / 'per_prediction_category.csv', prediction_rows)
    write_csv(output_dir / 'category_summary.csv', category_rows)
    write_csv(output_dir / 'per_car_detection_state.csv', car_records)
    write_csv(output_dir / 'car_keep_lost_rescued.csv', transition_rows)
    write_csv(output_dir / 'sanity_20_b0_true_positives.csv', sanity_rows)
    summary = {
        'experiment': 'P3A frozen non-Car vehicle overlap audit',
        'object_assignment': 'maximum rotated BEV IoU, then DontCare 2D IoU, else background',
        'object_bev_iou_threshold': args.object_bev_iou,
        'dontcare_2d_iou_threshold': args.dontcare_2d_iou,
        'car_detection_definition': 'GT name exactly Car and max final-prediction 3D IoU >= threshold',
        'car_3d_iou_threshold': args.car_3d_iou,
        'result_paths': {name: str(path) for name, path in result_paths.items()},
        'coordinate_reconstruction_audit': coordinate_summary,
        'sanity_b0_true_positive_count': len(baseline_tp),
        'sanity_20_all_iou_ge_threshold': bool(all(
            row['B0_max_3d_iou'] >= args.car_3d_iou for row in sanity_rows)),
        'category_summary': category_rows,
        'car_transitions': transition_rows,
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = [
        '# P3A vehicle-category audit', '',
        'Car predictions are assigned by max rotated BEV IoU >= %.2f; DontCare fallback uses 2D IoU >= %.2f.'
        % (args.object_bev_iou, args.dontcare_2d_iou), '',
        '## Prediction overlap categories', '',
        '| Variant | Category | Count | Fraction | Median score |',
        '|---|---|---:|---:|---:|',
    ]
    for row in category_rows:
        lines.append('| {variant} | {category} | {count} | '
                     '{fraction_all_car_predictions:.4f} | {score_median:.4f} |'.format(**row))
    lines.extend(['', '## True-Car Keep / Lost / Rescued', '',
                  '| Variant vs B0 | Difficulty | Car GT | Keep | Lost | Rescued | Missed both |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for row in transition_rows:
        lines.append('| {variant_vs_b0} | {difficulty} | {car_gt_count} | '
                     '{keep_count} | {lost_count} | {rescued_count} | {missed_both_count} |'.format(**row))
    (output_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
