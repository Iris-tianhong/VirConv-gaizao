"""Characterize frozen P3A Car Keep/Lost/Rescued groups without training."""

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np

from .diagnose_p3a_bev_3d_gap import (
    annotations_to_lidar, car_predictions, class_mask, normalized_names,
    pair_iou)


STATES = ('keep', 'lost', 'rescued', 'missed_both')
DIFFICULTIES = {'all': None, 'easy': 0, 'moderate': 1, 'hard': 2}
DISTANCE_SLICES = (
    ('0-30m', 0.0, 30.0), ('30-45m', 30.0, 45.0),
    ('45m+', 45.0, float('inf')),
)
SUMMARY_FEATURES = (
    'distance_m', 'vp_count_1p2', 'lidar_count_1p2', 'occlusion',
    'truncation', 'b0_score', 'b0_iou3d', 'variant_score',
    'variant_iou3d', 'delta_score', 'delta_iou3d',
)


def json_default(value):
    """Convert NumPy scalar/array values for Python's standard JSON encoder."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError('Object of type %s is not JSON serializable' % type(value).__name__)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kitti_root', type=Path, required=True)
    parser.add_argument('--baseline_result', type=Path, required=True)
    parser.add_argument('--variant_result', type=Path, required=True)
    parser.add_argument('--variant_name', default='RVP')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--car_3d_iou', type=float, default=0.7)
    parser.add_argument('--point_box_scale', type=float, default=1.2)
    parser.add_argument('--delta_epsilon', type=float, default=0.01)
    return parser.parse_args()


def load_predictions(path, infos):
    with path.resolve().open('rb') as stream:
        predictions = pickle.load(stream)
    if len(predictions) != len(infos):
        raise ValueError('%s has %d frames; expected %d' % (
            path, len(predictions), len(infos)))
    for index, annotation in enumerate(predictions):
        if 'frame_id' not in annotation:
            continue
        raw = np.asarray(annotation['frame_id']).reshape(-1)[0]
        actual = raw.decode('utf-8') if isinstance(raw, (bytes, np.bytes_)) else str(raw)
        expected = str(infos[index]['point_cloud']['lidar_idx'])
        if actual != expected:
            raise ValueError('%s frame alignment failed: %s != %s' % (
                path, actual, expected))
    return predictions


def car_metadata(info, calibration):
    annotations = info['annos']
    indices = np.asarray(annotations['index']).reshape(-1)
    names = normalized_names(annotations['name'], expected_count=len(indices))
    mask = (indices >= 0) & class_mask(names, 'Car')
    boxes = annotations_to_lidar(annotations, calibration, mask=mask)[:, :7]
    return {
        'boxes': boxes,
        'difficulty': np.asarray(
            annotations['difficulty'], dtype=np.int64).reshape(-1)[mask],
        'occlusion': np.asarray(
            annotations['occluded'], dtype=np.int64).reshape(-1)[mask],
        'truncation': np.asarray(
            annotations['truncated'], dtype=np.float64).reshape(-1)[mask],
    }


def best_prediction_per_gt(annotation, calibration, gt_boxes):
    predictions, scores = car_predictions(annotation, calibration)
    best_iou = np.zeros(len(gt_boxes), dtype=np.float64)
    best_score = np.full(len(gt_boxes), np.nan, dtype=np.float64)
    for gt_index, gt_box in enumerate(gt_boxes):
        for prediction, score in zip(predictions, scores):
            _, iou3d = pair_iou(prediction, gt_box)
            if iou3d > best_iou[gt_index]:
                best_iou[gt_index] = iou3d
                best_score[gt_index] = float(score)
    return best_iou, best_score


def points_in_scaled_box(points_xyz, box, scale):
    points = np.asarray(points_xyz, dtype=np.float64)
    offset = points - np.asarray(box[:3], dtype=np.float64)
    cosine, sine = np.cos(float(box[6])), np.sin(float(box[6]))
    local_x = cosine * offset[:, 0] + sine * offset[:, 1]
    local_y = -sine * offset[:, 0] + cosine * offset[:, 1]
    return (
        (np.abs(local_x) <= float(box[3]) * scale / 2.0)
        & (np.abs(local_y) <= float(box[4]) * scale / 2.0)
        & (np.abs(offset[:, 2]) <= float(box[5]) * scale / 2.0)
    )


def point_support(points, box, scale):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] < 4:
        raise ValueError('velodyne_depth points must have shape (N, >=4)')
    inside = points_in_scaled_box(points[:, :3], box, scale)
    tags = np.asarray(points[:, -1])
    virtual = np.isclose(tags, 1.0)
    lidar = np.isclose(tags, 2.0)
    unknown = ~(virtual | lidar)
    if np.any(unknown):
        raise ValueError('unexpected point source tags: %s' % np.unique(tags[unknown])[:10])
    return int(np.count_nonzero(inside & virtual)), int(np.count_nonzero(inside & lidar))


def transition_state(b0_iou, variant_iou, threshold):
    before, after = b0_iou >= threshold, variant_iou >= threshold
    return ('keep' if before and after else
            'lost' if before and not after else
            'rescued' if not before and after else 'missed_both')


def finite_summary(values):
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {
            'count_finite': 0, 'mean': float('nan'), 'median': float('nan'),
            'q25': float('nan'), 'q75': float('nan'),
        }
    return {
        'count_finite': int(len(array)), 'mean': float(np.mean(array)),
        'median': float(np.median(array)),
        'q25': float(np.percentile(array, 25)),
        'q75': float(np.percentile(array, 75)),
    }


def difficulty_rows(rows, variant_name):
    output = []
    for difficulty_name, maximum in DIFFICULTIES.items():
        selected_difficulty = [
            row for row in rows
            if maximum is None or 0 <= row['difficulty'] <= maximum
        ]
        for state in STATES:
            selected = [row for row in selected_difficulty if row['state'] == state]
            item = {
                'variant': variant_name, 'difficulty': difficulty_name,
                'state': state, 'count': len(selected),
            }
            for feature in SUMMARY_FEATURES:
                statistics = finite_summary([row[feature] for row in selected])
                for statistic, value in statistics.items():
                    item[feature + '_' + statistic] = value
            output.append(item)
    return output


def distance_rows(rows, variant_name):
    output = []
    for slice_name, low, high in DISTANCE_SLICES:
        sliced = [row for row in rows if low <= row['distance_m'] < high]
        for state in STATES:
            selected = [row for row in sliced if row['state'] == state]
            item = {
                'variant': variant_name, 'distance_slice': slice_name,
                'state': state, 'count': len(selected),
            }
            for feature in SUMMARY_FEATURES:
                statistics = finite_summary([row[feature] for row in selected])
                for statistic, value in statistics.items():
                    item[feature + '_' + statistic] = value
            output.append(item)
    return output


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    root = args.kitti_root.resolve()
    with (root / 'kitti_infos_val.pkl').open('rb') as stream:
        infos = pickle.load(stream)
    baseline = load_predictions(args.baseline_result, infos)
    variant = load_predictions(args.variant_result, infos)
    from pcdet.utils.calibration_kitti import Calibration
    calibration_dir = root / 'training' / 'calib'
    point_dir = root / 'training' / 'velodyne_depth'
    rows = []
    for frame_index, info in enumerate(infos):
        frame_id = str(info['point_cloud']['lidar_idx'])
        calibration = Calibration(calibration_dir / (frame_id + '.txt'))
        metadata = car_metadata(info, calibration)
        boxes = metadata['boxes']
        b0_iou, b0_score = best_prediction_per_gt(
            baseline[frame_index], calibration, boxes)
        variant_iou, variant_score = best_prediction_per_gt(
            variant[frame_index], calibration, boxes)
        points = np.load(point_dir / (frame_id + '.npy'), allow_pickle=False)
        for gt_index, box in enumerate(boxes):
            vp_count, lidar_count = point_support(
                points, box, args.point_box_scale)
            score_delta = (variant_score[gt_index] - b0_score[gt_index]
                           if np.isfinite(variant_score[gt_index])
                           and np.isfinite(b0_score[gt_index]) else float('nan'))
            rows.append({
                'frame_id': frame_id, 'car_index': gt_index,
                'state': transition_state(
                    b0_iou[gt_index], variant_iou[gt_index], args.car_3d_iou),
                'difficulty': int(metadata['difficulty'][gt_index]),
                'occlusion': int(metadata['occlusion'][gt_index]),
                'truncation': float(metadata['truncation'][gt_index]),
                'distance_m': float(np.linalg.norm(box[:2])),
                'vp_count_1p2': vp_count, 'lidar_count_1p2': lidar_count,
                'b0_iou3d': float(b0_iou[gt_index]),
                'variant_iou3d': float(variant_iou[gt_index]),
                'delta_iou3d': float(variant_iou[gt_index] - b0_iou[gt_index]),
                'b0_score': float(b0_score[gt_index]),
                'variant_score': float(variant_score[gt_index]),
                'delta_score': float(score_delta),
            })
    summaries = difficulty_rows(rows, args.variant_name)
    distance_summaries = distance_rows(rows, args.variant_name)
    keep = [row for row in rows if row['state'] == 'keep']
    epsilon = args.delta_epsilon
    keep_delta = {
        'count': len(keep),
        'iou_improved_count': sum(row['delta_iou3d'] > epsilon for row in keep),
        'iou_degraded_count': sum(row['delta_iou3d'] < -epsilon for row in keep),
        'iou_neutral_count': sum(abs(row['delta_iou3d']) <= epsilon for row in keep),
        'score_finite_pair_count': sum(np.isfinite(row['delta_score']) for row in keep),
        'score_improved_count': sum(row['delta_score'] > epsilon for row in keep
                                    if np.isfinite(row['delta_score'])),
        'score_degraded_count': sum(row['delta_score'] < -epsilon for row in keep
                                    if np.isfinite(row['delta_score'])),
        'delta_iou3d': finite_summary([row['delta_iou3d'] for row in keep]),
        'delta_score': finite_summary([row['delta_score'] for row in keep]),
    }
    state_counts = {state: sum(row['state'] == state for row in rows) for state in STATES}
    if state_counts['keep'] == 0:
        raise RuntimeError('sanity check failed: no Keep Car after canonical 3D conversion')
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / 'per_car.csv', rows)
    write_csv(output_dir / 'group_summary.csv', summaries)
    write_csv(output_dir / 'distance_summary.csv', distance_summaries)
    summary = {
        'experiment': 'P3A Lost/Rescued/Keep characterization',
        'variant': args.variant_name,
        'state_definition': 'GT name exactly Car; max final prediction 3D IoU crossing',
        'car_3d_iou_threshold': args.car_3d_iou,
        'point_support_definition': 'raw velodyne_depth points inside scaled GT box',
        'point_box_scale': args.point_box_scale,
        'state_counts_all_car': state_counts,
        'keep_delta_epsilon': epsilon,
        'keep_delta_summary': keep_delta,
        'groups': summaries,
        'distance_groups': distance_summaries,
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2,
                   default=json_default) + '\n', encoding='utf-8')
    lines = [
        '# P3A Car transition characterization', '',
        '**Variant:** `%s`' % args.variant_name, '',
        'Point support: raw `velodyne_depth` points inside %.1fx GT box.'
        % args.point_box_scale, '',
        '| Difficulty | State | Count | Distance med | VP med | LiDAR med | Occlusion med | Truncation med | B0 score med | B0 IoU med | Delta IoU med | Delta score med |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in summaries:
        lines.append(
            '| {difficulty} | {state} | {count} | {distance_m_median:.3f} | '
            '{vp_count_1p2_median:.1f} | {lidar_count_1p2_median:.1f} | '
            '{occlusion_median:.1f} | {truncation_median:.3f} | '
            '{b0_score_median:.4f} | {b0_iou3d_median:.4f} | '
            '{delta_iou3d_median:+.4f} | {delta_score_median:+.4f} |'.format(**row))
    lines.extend([
        '', '## Distance slices', '',
        '| Distance | State | Count | VP med | LiDAR med | B0 score med | Delta IoU med | Delta score med |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ])
    for row in distance_summaries:
        lines.append(
            '| {distance_slice} | {state} | {count} | '
            '{vp_count_1p2_median:.1f} | {lidar_count_1p2_median:.1f} | '
            '{b0_score_median:.4f} | {delta_iou3d_median:+.4f} | '
            '{delta_score_median:+.4f} |'.format(**row))
    lines.extend([
        '', '## Keep distribution', '',
        '- IoU improved / degraded / neutral: %d / %d / %d' % (
            keep_delta['iou_improved_count'], keep_delta['iou_degraded_count'],
            keep_delta['iou_neutral_count']),
        '- Score improved / degraded among finite pairs: %d / %d' % (
            keep_delta['score_improved_count'], keep_delta['score_degraded_count']),
    ])
    (output_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2,
                     default=json_default))


if __name__ == '__main__':
    main()
