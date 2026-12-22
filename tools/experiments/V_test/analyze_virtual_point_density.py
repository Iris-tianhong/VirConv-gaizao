"""Experiment A: distance-stratified virtual-point density on KITTI GT boxes.

The script is read-only with respect to KITTI.  Counts are taken from the
combined ``velodyne_depth`` array before the detector's StVD step: source tag
1 is virtual and source tag 2 is real LiDAR.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


DISTANCE_BINS = ((0.0, 20.0, '0-20m'), (20.0, 30.0, '20-30m'),
                 (30.0, 40.0, '30-40m'), (40.0, 50.0, '40-50m'),
                 (50.0, float('inf'), '50m+'))


def distance_bin(distance):
    for lower, upper, label in DISTANCE_BINS:
        if lower <= distance < upper:
            return label
    raise ValueError(f'negative or non-finite distance: {distance}')


def source_masks(points):
    if points.ndim != 2 or points.shape[1] < 4:
        raise ValueError(f'combined point array must be (N, >=4), got {points.shape}')
    if not np.isfinite(points[:, :3]).all():
        raise ValueError('combined point array contains non-finite XYZ values')
    tags = points[:, -1]
    lidar = np.isclose(tags, 2.0)
    virtual = np.isclose(tags, 1.0)
    unknown = ~(lidar | virtual)
    if np.any(unknown):
        values = np.unique(tags[unknown])[:10]
        raise ValueError(f'unknown point-source tag(s): {values.tolist()}')
    return lidar, virtual


def points_in_lidar_box(points_xyz, box):
    """Return a mask for [x,y,z,length,width,height,heading] LiDAR boxes."""
    box = np.asarray(box, dtype=np.float64)
    if box.shape != (7,) or not np.isfinite(box).all() or np.any(box[3:6] <= 0):
        raise ValueError(f'invalid LiDAR box: {box}')
    offsets = np.asarray(points_xyz, dtype=np.float64) - box[:3]
    cosine, sine = np.cos(box[6]), np.sin(box[6])
    local_x = cosine * offsets[:, 0] + sine * offsets[:, 1]
    local_y = -sine * offsets[:, 0] + cosine * offsets[:, 1]
    return ((np.abs(local_x) <= box[3] / 2) &
            (np.abs(local_y) <= box[4] / 2) &
            (np.abs(offsets[:, 2]) <= box[5] / 2))


def object_record(frame_id, object_index, class_name, box, points):
    lidar_mask, virtual_mask = source_masks(points)
    inside = points_in_lidar_box(points[:, :3], box)
    lidar_count = int(np.count_nonzero(inside & lidar_mask))
    virtual_count = int(np.count_nonzero(inside & virtual_mask))
    distance = float(np.hypot(box[0], box[1]))
    return {
        'frame_id': frame_id,
        'object_index': object_index,
        'class_name': class_name,
        'distance_m': distance,
        'distance_bin': distance_bin(distance),
        'lidar_points_in_gt': lidar_count,
        'virtual_points_in_gt': virtual_count,
        'virtual_to_lidar_ratio': virtual_count / (lidar_count + 1),
    }


def summarize(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[record['distance_bin']].append(record)
    summary = {'object_count': len(records), 'distance_bins': {}}
    for _, _, label in DISTANCE_BINS:
        rows = grouped[label]
        if not rows:
            summary['distance_bins'][label] = {'object_count': 0}
            continue
        lidar = np.array([row['lidar_points_in_gt'] for row in rows], dtype=np.float64)
        virtual = np.array([row['virtual_points_in_gt'] for row in rows], dtype=np.float64)
        ratio = np.array([row['virtual_to_lidar_ratio'] for row in rows], dtype=np.float64)
        summary['distance_bins'][label] = {
            'object_count': len(rows),
            'lidar_points_total': int(lidar.sum()),
            'virtual_points_total': int(virtual.sum()),
            'lidar_points_mean': float(lidar.mean()),
            'lidar_points_median': float(np.median(lidar)),
            'virtual_points_mean': float(virtual.mean()),
            'virtual_points_median': float(np.median(virtual)),
            'virtual_to_lidar_ratio_mean': float(ratio.mean()),
            'virtual_to_lidar_ratio_median': float(np.median(ratio)),
            'virtual_to_lidar_ratio_p25': float(np.percentile(ratio, 25)),
            'virtual_to_lidar_ratio_p75': float(np.percentile(ratio, 75)),
        }
    return summary


def lidar_box_from_object(obj, calib):
    location = calib.rect_to_lidar(obj.loc.reshape(1, 3))[0]
    location[2] += obj.h / 2
    return np.array([location[0], location[1], location[2], obj.l, obj.w, obj.h,
                     -(np.pi / 2 + obj.ry)], dtype=np.float64)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kitti_root', type=Path, required=True,
                        help='KITTI root containing ImageSets and training/.')
    parser.add_argument('--frame_list', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--classes', nargs='+', default=['Car'])
    return parser.parse_args()


def plot_summary(summary, output_dir):
    import matplotlib.pyplot as plt

    labels = [label for _, _, label in DISTANCE_BINS]
    bins = summary['distance_bins']
    series = [
        ('lidar_points_mean', 'LiDAR points / object', 'lidar_points_per_object.png'),
        ('virtual_points_mean', 'Virtual points / object', 'virtual_points_per_object.png'),
        ('virtual_to_lidar_ratio_mean', 'Virtual / (LiDAR + 1)', 'virtual_to_lidar_ratio.png'),
    ]
    figure_dir = output_dir / 'figures'
    figure_dir.mkdir(parents=True, exist_ok=True)
    for key, ylabel, filename in series:
        values = [bins[label].get(key, np.nan) for label in labels]
        fig, axis = plt.subplots(figsize=(7, 4))
        axis.plot(labels, values, marker='o')
        axis.set_xlabel('GT centre distance')
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(figure_dir / filename, dpi=160)
        plt.close(fig)


def main():
    args = parse_args()
    from pcdet.utils.calibration_kitti import Calibration
    from pcdet.utils.object3d_kitti import get_objects_from_label

    root = args.kitti_root.resolve()
    frame_ids = [line.strip() for line in args.frame_list.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not frame_ids:
        raise ValueError(f'empty frame list: {args.frame_list}')
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for frame_id in frame_ids:
        base = root / 'training'
        point_path = base / 'velodyne_depth' / f'{frame_id}.npy'
        label_path = base / 'label_2' / f'{frame_id}.txt'
        calib_path = base / 'calib' / f'{frame_id}.txt'
        missing = [str(path) for path in (point_path, label_path, calib_path) if not path.is_file()]
        if missing:
            raise FileNotFoundError('missing input(s): ' + ', '.join(missing))
        points = np.load(point_path, allow_pickle=False).astype(np.float32, copy=False)
        calibration = Calibration(calib_path)
        for index, obj in enumerate(get_objects_from_label(label_path)):
            if obj.cls_type not in args.classes:
                continue
            records.append(object_record(frame_id, index, obj.cls_type,
                                         lidar_box_from_object(obj, calibration), points))
    if not records:
        raise RuntimeError(f'no GT objects for classes {args.classes}')
    columns = list(records[0])
    with (output_dir / 'per_object.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    summary = summarize(records)
    summary.update({'status': 'complete', 'kitti_root': str(root),
                    'frame_list': str(args.frame_list.resolve()), 'classes': args.classes,
                    'frames_requested': len(frame_ids), 'definition':
                    'Pre-StVD counts from fused velodyne_depth source tags: virtual=1, lidar=2.'})
    (output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    plot_summary(summary, output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
