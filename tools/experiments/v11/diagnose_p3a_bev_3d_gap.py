"""Offline diagnosis of the P3A BEV/3D gap from frozen result.pkl files."""

import argparse
import csv
import json
import math
import pickle
from pathlib import Path

import numpy as np


SLICES = (
    ('all', 0.0, float('inf')),
    ('0-30m', 0.0, 30.0),
    ('30-45m', 30.0, 45.0),
    ('45m+', 45.0, float('inf')),
)
ERROR_NAMES = ('abs_x', 'abs_y', 'abs_z', 'abs_l', 'abs_w', 'abs_h', 'abs_yaw')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kitti_root', type=Path, required=True)
    parser.add_argument('--result', action='append', required=True,
                        help='NAME=/path/to/result.pkl; pass B0, RVP and RALL')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--minimum_match_bev_iou', type=float, default=0.1)
    parser.add_argument('--critical_iou', type=float, default=0.7)
    return parser.parse_args()


def _name_leaves(value):
    if isinstance(value, np.ndarray):
        for item in value.reshape(-1):
            for leaf in _name_leaves(item):
                yield leaf
    elif isinstance(value, (list, tuple)):
        for item in value:
            for leaf in _name_leaves(item):
                yield leaf
    elif isinstance(value, (bytes, np.bytes_)):
        yield value.decode('utf-8')
    else:
        yield str(value)


def normalized_names(values, expected_count=None):
    """Recursively flatten str/bytes/object KITTI names into Unicode."""
    names = np.asarray(list(_name_leaves(values)), dtype=np.str_)
    if expected_count is not None and len(names) != int(expected_count):
        raw = np.asarray(values)
        raise ValueError(
            'class-name count %d does not match box count %d; raw shape=%s dtype=%s'
            % (len(names), expected_count, raw.shape, raw.dtype))
    return names


def class_mask(names, target):
    """Avoid NumPy's version-dependent bytes/string comparison behavior."""
    return np.fromiter((str(name) == target for name in names),
                       dtype=bool, count=len(names))


def parse_results(values):
    result = {}
    for value in values:
        if '=' not in value:
            raise ValueError('--result must use NAME=/path/to/result.pkl')
        name, path = value.split('=', 1)
        if not name or name in result:
            raise ValueError('result names must be non-empty and unique')
        result[name] = Path(path).resolve()
    if len(result) < 2:
        raise ValueError('at least two result files are required')
    return result


def rectangle_corners(box):
    x, y, _, length, width, _, yaw = np.asarray(box, dtype=np.float64)
    local = np.asarray([
        [length / 2, width / 2], [-length / 2, width / 2],
        [-length / 2, -width / 2], [length / 2, -width / 2],
    ])
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray([[cosine, -sine], [sine, cosine]])
    return local.dot(rotation.T) + np.asarray([x, y])


def polygon_area(polygon):
    if len(polygon) < 3:
        return 0.0
    points = np.asarray(polygon, dtype=np.float64)
    return abs(float(np.dot(points[:, 0], np.roll(points[:, 1], -1))
                     - np.dot(points[:, 1], np.roll(points[:, 0], -1)))) / 2.0


def _inside(point, edge_start, edge_end):
    edge = edge_end - edge_start
    relative = point - edge_start
    return edge[0] * relative[1] - edge[1] * relative[0] >= -1e-10


def _intersection(first, second, edge_start, edge_end):
    direction_a = second - first
    direction_b = edge_end - edge_start
    denominator = direction_a[0] * direction_b[1] - direction_a[1] * direction_b[0]
    if abs(denominator) < 1e-12:
        return second
    offset = edge_start - first
    scale = (offset[0] * direction_b[1] - offset[1] * direction_b[0]) / denominator
    return first + scale * direction_a


def polygon_clip(subject, clip):
    output = [np.asarray(point, dtype=np.float64) for point in subject]
    for index in range(len(clip)):
        edge_start = np.asarray(clip[index], dtype=np.float64)
        edge_end = np.asarray(clip[(index + 1) % len(clip)], dtype=np.float64)
        source = output
        output = []
        if not source:
            break
        previous = source[-1]
        for current in source:
            current_inside = _inside(current, edge_start, edge_end)
            previous_inside = _inside(previous, edge_start, edge_end)
            if current_inside:
                if not previous_inside:
                    output.append(_intersection(previous, current, edge_start, edge_end))
                output.append(current)
            elif previous_inside:
                output.append(_intersection(previous, current, edge_start, edge_end))
            previous = current
    return output


def pair_iou(box_a, box_b):
    corners_a, corners_b = rectangle_corners(box_a), rectangle_corners(box_b)
    intersection_area = polygon_area(polygon_clip(corners_a, corners_b))
    area_a = float(box_a[3] * box_a[4])
    area_b = float(box_b[3] * box_b[4])
    bev_union = max(area_a + area_b - intersection_area, 1e-12)
    bev_iou = intersection_area / bev_union
    top = min(float(box_a[2] + box_a[5] / 2), float(box_b[2] + box_b[5] / 2))
    bottom = max(float(box_a[2] - box_a[5] / 2), float(box_b[2] - box_b[5] / 2))
    intersection_height = max(top - bottom, 0.0)
    intersection_volume = intersection_area * intersection_height
    volume_a = float(box_a[3] * box_a[4] * box_a[5])
    volume_b = float(box_b[3] * box_b[4] * box_b[5])
    volume_union = max(volume_a + volume_b - intersection_volume, 1e-12)
    return bev_iou, intersection_volume / volume_union


def iou_matrices(predictions, ground_truth):
    bev = np.zeros((len(predictions), len(ground_truth)), dtype=np.float64)
    iou3d = np.zeros_like(bev)
    for prediction_index, prediction in enumerate(predictions):
        for gt_index, gt in enumerate(ground_truth):
            bev[prediction_index, gt_index], iou3d[prediction_index, gt_index] = pair_iou(
                prediction, gt)
    return bev, iou3d


def greedy_match(bev_iou, minimum_iou):
    if not bev_iou.size:
        return []
    candidates = np.argwhere(bev_iou >= minimum_iou)
    order = sorted(candidates.tolist(), key=lambda pair: bev_iou[pair[0], pair[1]], reverse=True)
    used_predictions, used_gt, matches = set(), set(), []
    for prediction_index, gt_index in order:
        if prediction_index in used_predictions or gt_index in used_gt:
            continue
        used_predictions.add(prediction_index)
        used_gt.add(gt_index)
        matches.append((prediction_index, gt_index))
    return matches


def annotations_to_lidar(annotation, calibration, mask=None, converter=None):
    """Rebuild center-z LiDAR boxes through VirConv's canonical converter."""
    locations = np.asarray(annotation['location'], dtype=np.float64).reshape(-1, 3)
    dimensions = np.asarray(annotation['dimensions'], dtype=np.float64).reshape(-1, 3)
    rotations = np.asarray(annotation['rotation_y'], dtype=np.float64).reshape(-1, 1)
    if not (len(locations) == len(dimensions) == len(rotations)):
        raise ValueError(
            'annotation geometry lengths differ: location=%d dimensions=%d rotation=%d'
            % (len(locations), len(dimensions), len(rotations)))
    if mask is not None:
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        if len(mask) != len(locations):
            raise ValueError('annotation mask length does not match box count')
        locations, dimensions, rotations = locations[mask], dimensions[mask], rotations[mask]
    camera_boxes = np.concatenate((locations, dimensions, rotations), axis=1)
    if converter is None:
        from pcdet.utils.box_utils import boxes3d_kitti_camera_to_lidar
        converter = boxes3d_kitti_camera_to_lidar
    return np.asarray(converter(camera_boxes, calibration), dtype=np.float64)


def car_ground_truth(info, calibration):
    annotations = info['annos']
    object_mask = np.asarray(annotations['index']).reshape(-1) >= 0
    names = normalized_names(annotations['name'], expected_count=len(object_mask))
    object_names = names[object_mask]
    car_mask = object_mask & class_mask(names, 'Car')
    boxes = annotations_to_lidar(annotations, calibration, mask=car_mask)
    if len(boxes) != int(np.count_nonzero(object_names == 'Car')):
        raise ValueError('KITTI Car annotation conversion did not align')
    return boxes[:, :7]


def car_predictions(annotation, calibration):
    box_count = np.asarray(annotation['location']).reshape(-1, 3).shape[0]
    names = normalized_names(annotation['name'], expected_count=box_count)
    scores = np.asarray(annotation['score'], dtype=np.float64).reshape(-1)
    if len(scores) != box_count:
        raise ValueError('prediction score count does not match box count')
    mask = class_mask(names, 'Car')
    boxes = annotations_to_lidar(annotation, calibration, mask=mask)
    return boxes[:, :7], scores[mask]


def circular_error(first, second):
    return abs(math.atan2(math.sin(first - second), math.cos(first - second)))


def matched_row(variant, frame_id, prediction, gt, bev_iou, iou3d):
    errors = np.abs(np.asarray(prediction[:6]) - np.asarray(gt[:6]))
    return {
        'variant': variant, 'frame_id': frame_id,
        'distance_m': float(np.linalg.norm(gt[:2])),
        'bev_iou': float(bev_iou), 'iou3d': float(iou3d),
        'abs_x': float(errors[0]), 'abs_y': float(errors[1]),
        'abs_z': float(errors[2]), 'abs_l': float(errors[3]),
        'abs_w': float(errors[4]), 'abs_h': float(errors[5]),
        'abs_yaw': float(circular_error(prediction[6], gt[6])),
    }


def summarize_rows(rows, gt_distances, low, high, critical_iou):
    selected_gt = (gt_distances >= low) & (gt_distances < high)
    selected_rows = [row for row in rows if low <= row['distance_m'] < high]
    gt_count = int(selected_gt.sum())
    bev_good = sum(row['bev_iou'] >= critical_iou for row in selected_rows)
    iou3d_good = sum(row['iou3d'] >= critical_iou for row in selected_rows)
    gap = sum(row['bev_iou'] >= critical_iou and row['iou3d'] < critical_iou
              for row in selected_rows)
    result = {
        'gt_count': gt_count,
        'matched_count': len(selected_rows),
        'matched_rate': len(selected_rows) / gt_count if gt_count else float('nan'),
        'bev_iou_ge_critical_rate': bev_good / gt_count if gt_count else float('nan'),
        'iou3d_ge_critical_rate': iou3d_good / gt_count if gt_count else float('nan'),
        'bev_good_3d_bad_count': gap,
        'bev_good_3d_bad_rate_all_gt': gap / gt_count if gt_count else float('nan'),
        'bev_good_3d_bad_rate_given_bev_good': gap / bev_good if bev_good else float('nan'),
    }
    for metric in ('bev_iou', 'iou3d', *ERROR_NAMES):
        values = np.asarray([row[metric] for row in selected_rows], dtype=np.float64)
        result[metric + '_median'] = float(np.median(values)) if len(values) else float('nan')
        result[metric + '_mean'] = float(np.mean(values)) if len(values) else float('nan')
    return result


def load_predictions(path, infos):
    with path.open('rb') as stream:
        predictions = pickle.load(stream)
    if len(predictions) != len(infos):
        raise ValueError('%s contains %d frames, expected %d' % (
            path, len(predictions), len(infos)))
    for index, prediction in enumerate(predictions):
        if 'frame_id' not in prediction:
            continue
        actual = str(np.asarray(prediction['frame_id']).reshape(-1)[0])
        expected = str(infos[index]['point_cloud']['lidar_idx'])
        if actual != expected:
            raise ValueError('%s frame %d mismatch: %s != %s' % (
                path, index, actual, expected))
    return predictions


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    result_paths = parse_results(args.result)
    with (args.kitti_root.resolve() / 'kitti_infos_val.pkl').open('rb') as stream:
        infos = pickle.load(stream)
    predictions = {
        name: load_predictions(path, infos) for name, path in result_paths.items()
    }
    from pcdet.utils.calibration_kitti import Calibration
    calibration_dir = args.kitti_root.resolve() / 'training' / 'calib'
    calibrations = [Calibration(calibration_dir / (
        str(info['point_cloud']['lidar_idx']) + '.txt')) for info in infos]
    gt_by_frame = [
        car_ground_truth(info, calibration)
        for info, calibration in zip(infos, calibrations)
    ]
    gt_distances = np.concatenate([
        np.linalg.norm(boxes[:, :2], axis=1) for boxes in gt_by_frame
    ]) if gt_by_frame else np.empty(0)
    all_rows, summary_rows = [], []
    for variant, frame_predictions in predictions.items():
        variant_rows = []
        for info, calibration, gt_boxes, annotation in zip(
                infos, calibrations, gt_by_frame, frame_predictions):
            frame_id = str(info['point_cloud']['lidar_idx'])
            pred_boxes, _ = car_predictions(annotation, calibration)
            bev, iou3d = iou_matrices(pred_boxes, gt_boxes)
            for prediction_index, gt_index in greedy_match(
                    bev, args.minimum_match_bev_iou):
                variant_rows.append(matched_row(
                    variant, frame_id, pred_boxes[prediction_index], gt_boxes[gt_index],
                    bev[prediction_index, gt_index], iou3d[prediction_index, gt_index]))
        all_rows.extend(variant_rows)
        for slice_name, low, high in SLICES:
            summary_rows.append({
                'variant': variant, 'distance_slice': slice_name,
                **summarize_rows(variant_rows, gt_distances, low, high, args.critical_iou),
            })
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / 'matched_boxes.csv', all_rows)
    write_csv(output_dir / 'summary.csv', summary_rows)
    summary = {
        'experiment': 'VP-GP-P3A frozen BEV-vs-3D diagnosis',
        'matching': 'one-to-one greedy descending rotated BEV IoU',
        'minimum_match_bev_iou': args.minimum_match_bev_iou,
        'critical_iou': args.critical_iou,
        'result_paths': {name: str(path) for name, path in result_paths.items()},
        'rows': summary_rows,
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = [
        '# P3A BEV/3D gap diagnosis', '',
        'Matching: one-to-one greedy by rotated BEV IoU; minimum %.2f.'
        % args.minimum_match_bev_iou, '',
        '| Variant | Distance | GT | Matched | BEV>=%.1f | 3D>=%.1f | BEV good / 3D bad | med |z| | med |h| | med BEV IoU | med 3D IoU |'
        % (args.critical_iou, args.critical_iou),
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in summary_rows:
        lines.append(
            '| {variant} | {distance_slice} | {gt_count} | {matched_count} | '
            '{bev_iou_ge_critical_rate:.4f} | {iou3d_ge_critical_rate:.4f} | '
            '{bev_good_3d_bad_rate_all_gt:.4f} | {abs_z_median:.4f} | '
            '{abs_h_median:.4f} | {bev_iou_median:.4f} | {iou3d_median:.4f} |'.format(**row))
    (output_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
