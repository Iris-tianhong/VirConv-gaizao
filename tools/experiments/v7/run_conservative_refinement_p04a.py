"""VP-GP-P0.4A: frozen proposal-level conservative XY refinement.

Distance-conditional VP-count P20/P80 thresholds are estimated only on the
predefined calibration frames.  They are frozen before evaluating matched
held-out proposals.  This script does not run the detector, train a model,
perform NMS, evaluate KITTI AP, or select a lambda from held-out AP.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .diagnose_low_support_overrefinement import (
    DISTANCE_SLICES, boxes_iou3d_cpu, frame_car_gt_boxes, load_info_index,
    paired_iou,
)
from .diagnose_vp_geometry_distortion import load_export, parse_seed_bundle


DEFAULT_LAMBDAS = (0.0, 0.5, 0.75, 1.0)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_export_with_metadata(path):
    """Load proposal arrays plus metadata omitted by the shared slim loader."""
    path = Path(path)
    export = load_export(path)
    with np.load(path, allow_pickle=False) as data:
        if 'split_sha256' not in data.files:
            raise KeyError('%s misses split_sha256' % path)
        export['split_sha256'] = data['split_sha256']
    return export


def load_support_rows(path):
    required = {
        'seed_name', 'frame_id', 'proposal_index', 'vp_count',
        'distance_m', 'distance_slice',
    }
    rows, index = [], {}
    with Path(path).open('r', newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise KeyError('support CSV misses: %s' % sorted(missing))
        for source in reader:
            row = {
                'seed_name': source['seed_name'],
                'frame_id': source['frame_id'],
                'proposal_index': int(source['proposal_index']),
                'vp_count': float(source['vp_count']),
                'distance_m': float(source['distance_m']),
                'distance_slice': source['distance_slice'],
            }
            key = (row['seed_name'], row['frame_id'], row['proposal_index'])
            if key in index:
                raise ValueError('duplicate support row: %s' % (key,))
            index[key] = row
            rows.append(row)
    if not rows:
        raise ValueError('support CSV is empty')
    return rows, index


def calibrate_thresholds(rows, seed_names, calibration_frames):
    frame_set = set(str(value) for value in calibration_frames)
    output = []
    for seed in seed_names:
        for distance in DISTANCE_SLICES:
            values = np.asarray([
                row['vp_count'] for row in rows
                if row['seed_name'] == seed and row['frame_id'] in frame_set
                and row['distance_slice'] == distance
            ], dtype=np.float64)
            if len(values) < 20:
                raise ValueError('too few calibration proposals for %s %s' %
                                 (seed, distance))
            output.append({
                'seed_name': seed,
                'distance_slice': distance,
                'calibration_count': len(values),
                'p20_vp_count': float(np.percentile(values, 20)),
                'p80_vp_count': float(np.percentile(values, 80)),
            })
    return output


def support_class(vp_count, low_threshold, high_threshold):
    if vp_count < low_threshold:
        return 'low'
    if vp_count > high_threshold:
        return 'high'
    return 'middle'


def attenuate_xy(initial_box, fusion_box, value):
    result = np.asarray(fusion_box, dtype=np.float32).copy()
    result[:2] = (np.asarray(initial_box[:2], dtype=np.float32)
                  + float(value) * (np.asarray(fusion_box[:2], dtype=np.float32)
                                    - np.asarray(initial_box[:2], dtype=np.float32)))
    return result


def build_heldout_rows(exports, support_index, info_index, thresholds, split,
                       lambdas, point_cloud_range, small_needed_threshold):
    threshold_index = {
        (row['seed_name'], row['distance_slice']): row for row in thresholds
    }
    heldout = set(str(value) for value in split['held_out'])
    rows, failures = [], []
    max_distance_error = 0.0
    max_fusion_iou_error = 0.0
    for seed_name, export in exports.items():
        for frame_index, raw_frame_id in enumerate(export['frame_id']):
            frame_id = str(raw_frame_id)
            if frame_id not in heldout:
                continue
            selected = (export['valid'][frame_index]
                        & export['matched'][frame_index]
                        & np.isfinite(export['gain'][frame_index]))
            proposal_indices = np.flatnonzero(selected)
            if not len(proposal_indices):
                continue
            try:
                gt_boxes = frame_car_gt_boxes(
                    info_index[frame_id], point_cloud_range)
                gt_indices = export['gt_index'][frame_index, proposal_indices].astype(np.int64)
                if np.any(gt_indices < 0) or np.any(gt_indices >= len(gt_boxes)):
                    raise ValueError('gt_index is outside reconstructed GT range')
                initial = export['initial_rois'][frame_index, proposal_indices]
                fusion = export['boxes_f'][frame_index, proposal_indices]
                iou_initial = paired_iou(boxes_iou3d_cpu(initial, gt_boxes), gt_indices)
                iou_f_cpu = paired_iou(boxes_iou3d_cpu(fusion, gt_boxes), gt_indices)
                expected_f = export['iou_f'][frame_index, proposal_indices]
                max_fusion_iou_error = max(
                    max_fusion_iou_error,
                    float(np.max(np.abs(iou_f_cpu - expected_f))))
                lambda_ious = {}
                lambda_boxes = {}
                for value in lambdas:
                    boxes = np.stack([
                        attenuate_xy(initial[index], fusion[index], value)
                        for index in range(len(proposal_indices))
                    ])
                    lambda_boxes[value] = boxes
                    lambda_ious[value] = paired_iou(
                        boxes_iou3d_cpu(boxes, gt_boxes), gt_indices)
                for local_index, proposal_index in enumerate(proposal_indices):
                    gt = gt_boxes[gt_indices[local_index]]
                    key = (seed_name, frame_id, int(proposal_index))
                    if key not in support_index:
                        raise KeyError('missing support row: %s' % (key,))
                    support = support_index[key]
                    exported_distance = float(export['distance'][frame_index, proposal_index])
                    max_distance_error = max(
                        max_distance_error,
                        abs(float(np.linalg.norm(gt[:2])) - exported_distance))
                    distance = support['distance_slice']
                    threshold = threshold_index[(seed_name, distance)]
                    category = support_class(
                        support['vp_count'], threshold['p20_vp_count'],
                        threshold['p80_vp_count'])
                    needed = float(np.linalg.norm(initial[local_index, :2] - gt[:2]))
                    fusion_error = float(np.linalg.norm(fusion[local_index, :2] - gt[:2]))
                    common = {
                        'seed_name': seed_name,
                        'frame_id': frame_id,
                        'proposal_index': int(proposal_index),
                        'proposal_id': int(export['proposal_id'][frame_index, proposal_index]),
                        'gt_index': int(gt_indices[local_index]),
                        'distance_m': exported_distance,
                        'distance_slice': distance,
                        'vp_count': support['vp_count'],
                        'support_class': category,
                        'needed_xy_m': needed,
                        'small_needed': bool(needed < small_needed_threshold),
                        'xy_gain': float(export['gain'][frame_index, proposal_index]),
                        'iou_initial': float(iou_initial[local_index]),
                        'iou_f': float(expected_f[local_index]),
                        'fusion_xy_error_m': fusion_error,
                    }
                    for value in lambdas:
                        box = lambda_boxes[value][local_index]
                        error = float(np.linalg.norm(box[:2] - gt[:2]))
                        rows.append({
                            **common,
                            'lambda': float(value),
                            'lambda_xy_error_m': error,
                            'delta_xy_error_m': error - fusion_error,
                            'iou_lambda': float(lambda_ious[value][local_index]),
                            'delta_iou': float(
                                lambda_ious[value][local_index] - expected_f[local_index]),
                        })
            except Exception as error:
                failures.append({'seed_name': seed_name, 'frame_id': frame_id,
                                 'reason': str(error)})
    return rows, failures, max_distance_error, max_fusion_iou_error


def finite_median(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else float('nan')


def summarize_subset(rows, seed, support, distance, value, gain_threshold,
                     side_effect_epsilon, iou_threshold):
    subset = [row for row in rows
              if row['seed_name'] == seed and row['support_class'] == support
              and row['lambda'] == value
              and (distance == 'all' or row['distance_slice'] == distance)]
    if not subset:
        raise ValueError('empty held-out subset: %s %s %s %s' %
                         (seed, support, distance, value))
    harmed = [row for row in subset if row['xy_gain'] > gain_threshold]
    small = [row for row in subset if row['small_needed']]
    rescue = sum(row['iou_f'] < iou_threshold
                 and row['iou_lambda'] >= iou_threshold for row in subset)
    damage = sum(row['iou_f'] >= iou_threshold
                 and row['iou_lambda'] < iou_threshold for row in subset)
    small_fusion_damage = np.mean([
        row['iou_f'] < row['iou_initial'] - gain_threshold for row in small
    ]) if small else float('nan')
    small_lambda_damage = np.mean([
        row['iou_lambda'] < row['iou_initial'] - gain_threshold for row in small
    ]) if small else float('nan')
    return {
        'seed_name': seed,
        'support_class': support,
        'distance_slice': distance,
        'lambda': float(value),
        'proposal_count': len(subset),
        'median_delta_xy_error_m': finite_median(
            [row['delta_xy_error_m'] for row in subset]),
        'mean_delta_xy_error_m': float(np.mean([
            row['delta_xy_error_m'] for row in subset])),
        'xy_error_improvement_rate': float(np.mean([
            row['delta_xy_error_m'] < 0 for row in subset])),
        'harmed_count': len(harmed),
        'harmed_repair_rate': (float(np.mean([
            row['delta_xy_error_m'] < 0 for row in harmed]))
                               if harmed else float('nan')),
        'side_effect_rate': float(np.mean([
            row['delta_xy_error_m'] > side_effect_epsilon for row in subset])),
        'median_delta_iou': finite_median([row['delta_iou'] for row in subset]),
        'mean_delta_iou': float(np.mean([row['delta_iou'] for row in subset])),
        'critical_rescue_count': int(rescue),
        'critical_damage_count': int(damage),
        'critical_net_count': int(rescue - damage),
        'small_needed_count': len(small),
        'small_fusion_damage_rate': float(small_fusion_damage),
        'small_lambda_damage_rate': float(small_lambda_damage),
        'small_damage_rate_reduction': float(
            small_fusion_damage - small_lambda_damage),
    }


def summarize(rows, seed_names, lambdas, gain_threshold,
              side_effect_epsilon, iou_threshold):
    output = []
    for seed in seed_names:
        for support in ('low', 'high'):
            for distance in ('all',) + DISTANCE_SLICES:
                for value in lambdas:
                    output.append(summarize_subset(
                        rows, seed, support, distance, value, gain_threshold,
                        side_effect_epsilon, iou_threshold))
    return output


def build_gate(metrics, seed_names, lambdas):
    index = {(row['seed_name'], row['support_class'], row['distance_slice'],
              row['lambda']): row for row in metrics}
    output = []
    for value in lambdas:
        if value >= 1.0:
            continue
        low = [index[(seed, 'low', 'all', value)] for seed in seed_names]
        high = [index[(seed, 'high', 'all', value)] for seed in seed_names]
        both_error = all(row['median_delta_xy_error_m'] < 0 for row in low)
        both_critical = all(row['critical_net_count'] > 0 for row in low)
        both_small = all(row['small_damage_rate_reduction'] > 0 for row in low)
        support_specific = all(
            low_row['median_delta_xy_error_m']
            < high_row['median_delta_xy_error_m']
            for low_row, high_row in zip(low, high))
        far_rows = [index[(seed, 'low', distance, value)]
                    for seed in seed_names for distance in ('30-45m', '45m+')]
        far_positive = sum(row['median_delta_xy_error_m'] < 0 for row in far_rows)
        no_seed_reversal = all(
            row['mean_delta_xy_error_m'] <= 0 for row in low)
        passed = all((both_error, both_critical, both_small,
                      support_specific, far_positive >= 3, no_seed_reversal))
        output.append({
            'lambda': float(value),
            'both_seed_median_error_improves': bool(both_error),
            'both_seed_critical_net_positive': bool(both_critical),
            'both_seed_small_damage_reduces': bool(both_small),
            'low_better_than_high_both_seeds': bool(support_specific),
            'far_positive_comparisons': int(far_positive),
            'far_comparison_count': len(far_rows),
            'no_seed_mean_error_reversal': bool(no_seed_reversal),
            'passes_p04a_gate': bool(passed),
        })
    return output


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(summary, gates, metrics, path):
    index = {(row['seed_name'], row['support_class'], row['distance_slice'],
              row['lambda']): row for row in metrics}
    lines = [
        '# VP-GP-P0.4A conservative refinement value test', '',
        '- P20/P80 thresholds use calibration frames only.',
        '- All metrics below use held-out matched proposals only.',
        '- No NMS, AP evaluation, or held-out lambda tuning is performed.', '',
        '| Lambda | Both-seed error | Critical net | Small damage | Low > High | Far positive | Gate |',
        '|---:|---|---|---|---|---:|---|',
    ]
    for row in gates:
        lines.append('| {lambda:.2f} | {both_seed_median_error_improves} | {both_seed_critical_net_positive} | {both_seed_small_damage_reduces} | {low_better_than_high_both_seeds} | {far_positive_comparisons}/{far_comparison_count} | {passes_p04a_gate} |'.format(**row))
    lines.extend(['', '## Held-out low-support results', '',
                  '| Seed | Lambda | Median dXY | Repair H | Side effect | Rescue-Damage | Small damage reduction |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for seed in summary['seed_names']:
        for value in summary['lambdas']:
            if value >= 1.0:
                continue
            row = index[(seed, 'low', 'all', value)]
            lines.append('| {} | {:.2f} | {:+.4f} | {:.3f} | {:.3f} | {:+d} | {:+.3f} |'.format(
                seed, value, row['median_delta_xy_error_m'],
                row['harmed_repair_rate'], row['side_effect_rate'],
                row['critical_net_count'], row['small_damage_rate_reduction']))
    lines.extend(['', 'Passed lambdas: ' + (
        ', '.join(str(value) for value in summary['passed_lambdas'])
        if summary['passed_lambdas'] else 'none'),
        '', 'Only a passed lambda set may advance to a separate multi-split real-AP experiment.'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed_bundle', action='append', type=parse_seed_bundle,
                        required=True, help='Repeat twice: NAME=PROPOSALS_NPZ')
    parser.add_argument('--support_csv', type=Path, required=True)
    parser.add_argument('--split_file', type=Path, required=True)
    parser.add_argument('--kitti_root', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--lambdas', type=float, nargs='+',
                        default=list(DEFAULT_LAMBDAS))
    parser.add_argument('--gain_threshold', type=float, default=0.01)
    parser.add_argument('--iou_threshold', type=float, default=0.7)
    parser.add_argument('--small_needed_threshold', type=float, default=0.2)
    parser.add_argument('--side_effect_epsilon', type=float, default=0.01)
    parser.add_argument('--point_cloud_range', type=float, nargs=6,
                        default=[0, -40, -3, 70.4, 40, 1])
    return parser.parse_args()


def main():
    args = parse_args()
    lambdas = sorted(set(float(value) for value in args.lambdas))
    if lambdas != list(DEFAULT_LAMBDAS):
        raise ValueError('P0.4A freezes --lambdas to 0 0.5 0.75 1')
    if len(args.seed_bundle) != 2 or len(set(name for name, _ in args.seed_bundle)) != 2:
        raise ValueError('exactly two uniquely named --seed_bundle values are required')
    exports = {
        name: load_export_with_metadata(path.resolve())
        for name, path in args.seed_bundle
    }
    split = read_json(args.split_file)
    for export in exports.values():
        if str(export['split_sha256']) != split['sha256']:
            raise ValueError('proposal export/split mismatch')
    support_rows, support_index = load_support_rows(args.support_csv.resolve())
    seed_names = list(exports)
    thresholds = calibrate_thresholds(
        support_rows, seed_names, split['calibration'])
    info_path = args.kitti_root.resolve() / 'kitti_infos_val.pkl'
    info_index = load_info_index(info_path)
    rows, failures, distance_error, iou_error = build_heldout_rows(
        exports, support_index, info_index, thresholds, split, lambdas,
        args.point_cloud_range, args.small_needed_threshold)
    if not rows:
        raise RuntimeError('no held-out rows produced')
    if distance_error > 1e-3:
        raise ValueError('GT distance audit failed: max error=%g' % distance_error)
    if iou_error > 2e-3:
        raise ValueError('Fusion IoU audit failed: max error=%g' % iou_error)
    metrics = summarize(
        rows, seed_names, lambdas, args.gain_threshold,
        args.side_effect_epsilon, args.iou_threshold)
    gates = build_gate(metrics, seed_names, lambdas)
    passed = [row['lambda'] for row in gates if row['passes_p04a_gate']]
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / 'calibration_thresholds.csv', thresholds)
    write_csv(output_dir / 'counterfactual_per_proposal.csv', rows)
    write_csv(output_dir / 'heldout_metrics.csv', metrics)
    write_csv(output_dir / 'gate_summary.csv', gates)
    write_csv(output_dir / 'failed_frames.csv', failures)
    summary = {
        'status': 'complete' if not failures else 'partial',
        'experiment': 'VP-GP-P0.4A',
        'seed_names': seed_names,
        'split_sha256': split['sha256'],
        'calibration_frame_count': len(split['calibration']),
        'heldout_frame_count': len(split['held_out']),
        'heldout_counterfactual_row_count': len(rows),
        'lambdas': lambdas,
        'low_support_definition': 'vp_count < calibration distance-slice P20',
        'high_support_control': 'vp_count > calibration distance-slice P80',
        'small_needed_threshold_m': args.small_needed_threshold,
        'side_effect_epsilon_m': args.side_effect_epsilon,
        'iou_threshold': args.iou_threshold,
        'max_gt_distance_audit_error_m': distance_error,
        'max_fusion_iou_audit_error': iou_error,
        'failed_frame_count': len(failures),
        'passed_lambdas': passed,
        'intervention_supported': bool(passed),
        'scope': 'proposal-level held-out value test; no NMS or KITTI AP',
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, gates, metrics, output_dir / 'report.md')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
