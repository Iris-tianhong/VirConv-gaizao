"""Paired lateral correction from the two visible contacts on one axle."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .contact_pilot import camera_matrix, lateral_center, project, wheel_offset, write_csv


def axle_pairs(annotation):
    points = annotation['points']
    pairs = []
    for axle in ('front', 'rear'):
        left = [p for p in points if p['wheel'] == axle+'_left']
        right = [p for p in points if p['wheel'] == axle+'_right']
        if len(left) == len(right) == 1:
            pairs.append((axle, left+right))
    note_conflict = (len(points) == 2 and '同轴' in annotation.get('note', '') and not pairs
                     and {p['wheel'].split('_')[0] for p in points} == {'front', 'rear'})
    return pairs, note_conflict


def axle_y(matrix, box, axle, points):
    offsets = [wheel_offset(box, axle+'_'+side) for side in ('left', 'right')]
    # Pair by image order, independent of the clicks' left/right identities.
    offsets.sort(key=lambda offset: project(matrix, box[:3]+offset)[0])
    measured = sorted(p['u'] for p in points)
    y = [lateral_center(matrix, box[:3], offset, u) for offset, u in zip(offsets, measured)]
    return float(np.mean(y)), float(abs(y[1]-y[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--reviewed', type=Path, required=True)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--gt-dir', type=Path, required=True)
    args = parser.parse_args()
    source = args.annotations.read_bytes()
    metadata = json.loads((args.reviewed/'summary.json').read_text(encoding='utf-8'))
    if metadata['annotation_sha256'] != hashlib.sha256(source).hexdigest():
        raise ValueError('The reviewed run uses different annotations')
    with (args.reviewed/'vehicles.csv').open(encoding='utf-8-sig', newline='') as f:
        vehicle_rows = {(r['frame'], int(r['prediction_index'])): r for r in csv.DictReader(f)}
    pairs_rows, records, conflicts = [], [], []
    for item in json.loads(source)['samples']:
        frame = item['frame']
        annotation = item['annotation']
        pairs, conflict = axle_pairs(annotation)
        if conflict:
            conflicts.append(frame)
        if not pairs:
            continue
        row = vehicle_rows[(frame, item['prediction_index'])]
        matrix = camera_matrix(args.training/'calib'/(frame+'.txt'))
        box = np.array(item['box_lidar'])
        estimates = []
        for axle, points in pairs:
            estimate, disagreement = axle_y(matrix, box, axle, points)
            estimates.append(estimate)
            pairs_rows.append(dict(frame=frame, prediction_index=item['prediction_index'], axle=axle,
                                   u_first_px=min(p['u'] for p in points), u_second_px=max(p['u'] for p in points),
                                   estimated_y_m=estimate, wheel_y_disagreement_m=disagreement,
                                   far_gt=row['far_gt']))
        if row['far_gt'] != 'True':
            continue
        with np.load(str(args.gt_dir/(frame+'.npz')), allow_pickle=False) as d:
            gt_y = float(d['gt'][int(row['gt_index']), 1])
        corrected = float(np.median(estimates))
        records.append(dict(frame=frame, prediction_index=item['prediction_index'], axles=len(estimates),
                            original_y_error_m=abs(float(box[1])-gt_y),
                            point_y_error_m=float(row['direction_y_error_m']),
                            axle_y_error_m=abs(corrected-gt_y), axle_y_m=corrected))
    if not records:
        raise ValueError('No axle pairs with fixed far-GT association')
    results = {}
    for key in ('original_y_error_m', 'point_y_error_m', 'axle_y_error_m'):
        results[key] = float(np.mean([r[key] for r in records]))
    summary = dict(annotation_sha256=metadata['annotation_sha256'],
                   pairs_all=len(pairs_rows), vehicles_all=len({r['frame'] for r in pairs_rows}),
                   paired_far_vehicles=len(records), conflict_frames=conflicts, means=results,
                   axle_improved_vs_original=sum(r['axle_y_error_m'] < r['original_y_error_m'] for r in records),
                   method='same-axle grouping by labels; sorted projected and observed u; mean per axle, median per car')
    write_csv(args.reviewed/'axle_pairs.csv', pairs_rows)
    write_csv(args.reviewed/'axle_vehicles.csv', records)
    (args.reviewed/'axle_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
