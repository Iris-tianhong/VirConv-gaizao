"""VP-GP-P0.3: diagnose low-support Fusion XY over-refinement.

This is a frozen offline analysis.  It joins V6 proposal exports, VP-GP-P0
per-proposal VP counts, and immutable KITTI validation infos.  It does not run
the detector, train a model, change NMS, or tune a residual attenuation rule.
"""

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np

from .diagnose_vp_geometry_distortion import load_export, parse_seed_bundle


DISTANCE_SLICES = ('0-15m', '15-30m', '30-45m', '45m+')
MECHANISMS = (
    ('projection_abs_error', -1.0),
    ('cosine', 1.0),
    ('lateral_m', -1.0),
)


def load_support(path):
    required = {'seed_name', 'frame_id', 'proposal_index', 'vp_count'}
    result = {}
    with Path(path).open('r', newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise KeyError('support CSV misses: %s' % sorted(missing))
        for row in reader:
            key = (row['seed_name'], row['frame_id'], int(row['proposal_index']))
            if key in result:
                raise ValueError('duplicate support row: %s' % (key,))
            result[key] = float(row['vp_count'])
    if not result:
        raise ValueError('support CSV is empty')
    return result


def load_info_index(path):
    with Path(path).open('rb') as handle:
        infos = pickle.load(handle)
    result = {str(info['point_cloud']['lidar_idx']): info for info in infos}
    if len(result) != len(infos):
        raise ValueError('KITTI info contains duplicate frame ids')
    return result


def frame_car_gt_boxes(info, point_cloud_range):
    """Reproduce evaluation-time Car filtering and range masking."""
    annos = info['annos']
    names = np.asarray(annos['name'])
    object_mask = np.asarray(annos['index']) >= 0
    object_names = names[object_mask]
    boxes = np.asarray(annos['gt_boxes_lidar'], dtype=np.float32)
    if len(object_names) != len(boxes):
        raise ValueError('KITTI object names and gt_boxes_lidar do not align')
    boxes = boxes[object_names == 'Car', :7]
    from pcdet.utils import box_utils
    keep = box_utils.mask_boxes_outside_range_numpy(
        boxes, np.asarray(point_cloud_range, dtype=np.float32), min_num_corners=1)
    return boxes[keep]


def boxes_iou3d_cpu(boxes_a, boxes_b):
    """Compute 3D IoU from OpenPCDet's exact rotated-BEV CPU kernel."""
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float64)
    bev_iou = np.asarray(iou3d_nms_utils.boxes_bev_iou_cpu(a, b), dtype=np.float64)
    area_a = (a[:, 3] * a[:, 4]).astype(np.float64)[:, None]
    area_b = (b[:, 3] * b[:, 4]).astype(np.float64)[None, :]
    overlap_bev = bev_iou * (area_a + area_b) / np.maximum(1.0 + bev_iou, 1e-12)
    a_min = (a[:, 2] - a[:, 5] / 2.0).astype(np.float64)[:, None]
    a_max = (a[:, 2] + a[:, 5] / 2.0).astype(np.float64)[:, None]
    b_min = (b[:, 2] - b[:, 5] / 2.0).astype(np.float64)[None, :]
    b_max = (b[:, 2] + b[:, 5] / 2.0).astype(np.float64)[None, :]
    overlap_h = np.maximum(np.minimum(a_max, b_max) - np.maximum(a_min, b_min), 0.0)
    overlap_3d = overlap_bev * overlap_h
    volume_a = (area_a * a[:, 5].astype(np.float64)[:, None])
    volume_b = (area_b * b[:, 5].astype(np.float64)[None, :])
    return overlap_3d / np.maximum(volume_a + volume_b - overlap_3d, 1e-12)


def paired_iou(matrix, gt_index):
    rows = np.arange(len(gt_index), dtype=np.int64)
    return matrix[rows, np.asarray(gt_index, dtype=np.int64)]


def correction_metrics(initial_xy, refined_xy, gt_xy, min_needed=0.2,
                       epsilon=1e-8):
    initial_xy = np.asarray(initial_xy, dtype=np.float64)
    refined_xy = np.asarray(refined_xy, dtype=np.float64)
    gt_xy = np.asarray(gt_xy, dtype=np.float64)
    needed = gt_xy - initial_xy
    correction = refined_xy - initial_xy
    needed_norm = float(np.linalg.norm(needed))
    correction_norm = float(np.linalg.norm(correction))
    stable = needed_norm >= min_needed
    dot = float(np.dot(correction, needed))
    cross = float(correction[0] * needed[1] - correction[1] * needed[0])
    ratio = cosine = projection = lateral = projection_error = float('nan')
    if stable:
        ratio = correction_norm / (needed_norm + epsilon)
        cosine = dot / (correction_norm * needed_norm + epsilon)
        projection = dot / (needed_norm * needed_norm + epsilon)
        lateral = abs(cross) / (needed_norm + epsilon)
        projection_error = abs(projection - 1.0)
    return {
        'needed_xy_m': needed_norm,
        'move_m': correction_norm,
        'ratio': ratio,
        'cosine': cosine,
        'projection': projection,
        'projection_abs_error': projection_error,
        'lateral_m': lateral,
        'wrong_direction': float(projection < 0) if stable else float('nan'),
        'overshoot': float(projection > 1) if stable else float('nan'),
        'under_correction': (float(0 <= projection < 1)
                             if stable else float('nan')),
    }


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    if int(finite.sum()) < 3:
        return float('nan')
    from scipy.stats import spearmanr
    return float(spearmanr(x[finite], y[finite])[0])


def median(rows, field):
    values = np.asarray([row[field] for row in rows], dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else float('nan')


def mean(rows, field):
    values = np.asarray([row[field] for row in rows], dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float('nan')


def quintile_analysis(rows, seed_name, distance_label, gain_threshold):
    ordered = sorted(rows, key=lambda row: row['vp_count'])
    output = []
    if not ordered:
        return output
    for quintile, indices in enumerate(np.array_split(np.arange(len(ordered)), 5), 1):
        subset = [ordered[int(index)] for index in indices]
        support = np.asarray([row['vp_count'] for row in subset], dtype=np.float64)
        item = {
            'seed_name': seed_name,
            'distance_slice': distance_label,
            'quintile': quintile,
            'proposal_count': len(subset),
            'stable_ratio_count': sum(row['needed_xy_m'] >= 0.2 for row in subset),
            'vp_count_min': float(support.min()),
            'vp_count_median': float(np.median(support)),
            'vp_count_max': float(support.max()),
            'needed_xy_median': median(subset, 'needed_xy_m'),
            'fusion_harm_rate': float(np.mean(
                [row['xy_gain'] > gain_threshold for row in subset])),
        }
        for branch in ('f', 'p'):
            for metric in ('move_m', 'ratio', 'projection', 'projection_abs_error',
                           'cosine', 'lateral_m'):
                item[branch + '_' + metric + '_median'] = median(
                    subset, branch + '_' + metric)
            for metric in ('wrong_direction', 'overshoot', 'under_correction'):
                item[branch + '_' + metric + '_rate'] = mean(
                    subset, branch + '_' + metric)
        output.append(item)
    return output


def trend_analysis(rows, quintiles, seed_name, distance_label):
    result = {
        'seed_name': seed_name,
        'distance_slice': distance_label,
        'proposal_count': len(rows),
        'small_needed_count': sum(row['small_needed'] for row in rows),
    }
    support = [row['vp_count'] for row in rows]
    for branch in ('f', 'p'):
        for metric, _ in MECHANISMS:
            result[branch + '_' + metric + '_support_spearman'] = spearman(
                support, [row[branch + '_' + metric] for row in rows])
            low = quintiles[0][branch + '_' + metric + '_median']
            high = quintiles[-1][branch + '_' + metric + '_median']
            # Positive means low support has worse quality for every mechanism.
            result[branch + '_' + metric + '_low_support_penalty'] = (
                high - low if metric == 'cosine' else low - high)
    return result


def small_needed_analysis(rows, seed_name, distance_label, gain_threshold):
    selected = sorted(
        [row for row in rows if row['small_needed']], key=lambda row: row['vp_count'])
    output = []
    if not selected:
        return output
    for quintile, indices in enumerate(np.array_split(np.arange(len(selected)), 5), 1):
        subset = [selected[int(index)] for index in indices]
        support = np.asarray([row['vp_count'] for row in subset], dtype=np.float64)
        output.append({
            'seed_name': seed_name,
            'distance_slice': distance_label,
            'quintile': quintile,
            'proposal_count': len(subset),
            'vp_count_median': float(np.median(support)),
            'needed_xy_median': median(subset, 'needed_xy_m'),
            'f_move_median': median(subset, 'f_move_m'),
            'p_move_median': median(subset, 'p_move_m'),
            'f_iou_change_median': median(subset, 'f_iou_change_from_initial'),
            'p_iou_change_median': median(subset, 'p_iou_change_from_initial'),
            'f_iou_damage_rate': float(np.mean([
                row['f_iou_change_from_initial'] < -gain_threshold for row in subset])),
            'p_iou_damage_rate': float(np.mean([
                row['p_iou_change_from_initial'] < -gain_threshold for row in subset])),
        })
    return output


def analyze(rows, gain_threshold):
    seed_names = list(dict.fromkeys(row['seed_name'] for row in rows))
    quintiles, trends, small = [], [], []
    for seed in seed_names:
        seed_rows = [row for row in rows if row['seed_name'] == seed]
        for label in ('all',) + DISTANCE_SLICES:
            subset = (seed_rows if label == 'all' else
                      [row for row in seed_rows if row['distance_slice'] == label])
            if not subset:
                continue
            q = quintile_analysis(subset, seed, label, gain_threshold)
            quintiles.extend(q)
            trends.append(trend_analysis(subset, q, seed, label))
            small.extend(small_needed_analysis(
                subset, seed, label, gain_threshold))
    return seed_names, quintiles, trends, small


def mechanism_gate(trends, seed_names):
    index = {(row['seed_name'], row['distance_slice']): row for row in trends}
    output = []
    for metric, expected_sign in MECHANISMS:
        overall_direction = all(
            expected_sign * index[(seed, 'all')][
                'f_' + metric + '_support_spearman'] > 0
            for seed in seed_names)
        far_direction = all(
            expected_sign * index[(seed, distance)][
                'f_' + metric + '_support_spearman'] > 0
            for seed in seed_names for distance in ('30-45m', '45m+'))
        fusion_worse_than_p = all(
            index[(seed, 'all')]['f_' + metric + '_low_support_penalty']
            > max(0.0, index[(seed, 'all')]['p_' + metric + '_low_support_penalty'])
            for seed in seed_names)
        output.append({
            'mechanism': metric,
            'both_seed_overall_direction': bool(overall_direction),
            'both_seed_far_direction': bool(far_direction),
            'fusion_penalty_stronger_than_p_both_seeds': bool(fusion_worse_than_p),
            'passes_directional_gate': bool(
                overall_direction and far_direction and fusion_worse_than_p),
        })
    return output


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(summary, gates, trends, small, path):
    index = {(row['seed_name'], row['distance_slice']): row for row in trends}
    small_index = {(row['seed_name'], row['distance_slice'], row['quintile']): row
                   for row in small}
    lines = [
        '# VP-GP-P0.3 low-support over-refinement diagnosis', '',
        '- Frozen offline analysis; no model training or AP tuning.',
        '- Ratios/directions use proposals needing at least 0.2 m XY correction.',
        '- Support quintiles are recomputed inside every distance slice.', '',
        '| Mechanism | Both seeds | Far slices | Fusion > P | Gate |',
        '|---|---|---|---|---|',
    ]
    for row in gates:
        lines.append('| {mechanism} | {both_seed_overall_direction} | {both_seed_far_direction} | {fusion_penalty_stronger_than_p_both_seeds} | {passes_directional_gate} |'.format(**row))
    lines.extend(['', '## Overall support trends', '',
                  '| Seed | F |T-1| rho | P |T-1| rho | F cosine rho | P cosine rho | F lateral rho | P lateral rho |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for seed in summary['seed_names']:
        row = index[(seed, 'all')]
        lines.append('| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |'.format(
            seed,
            row['f_projection_abs_error_support_spearman'],
            row['p_projection_abs_error_support_spearman'],
            row['f_cosine_support_spearman'], row['p_cosine_support_spearman'],
            row['f_lateral_m_support_spearman'], row['p_lateral_m_support_spearman']))
    lines.extend(['', '## Small-needed-correction group: lowest vs highest support', '',
                  '| Seed | Distance | Low-Q F move | High-Q F move | Low-Q F damage | High-Q F damage |',
                  '|---|---|---:|---:|---:|---:|'])
    for seed in summary['seed_names']:
        for distance in ('all', '30-45m', '45m+'):
            low = small_index.get((seed, distance, 1))
            high = small_index.get((seed, distance, 5))
            if low is None or high is None:
                continue
            lines.append('| {} | {} | {:.4f} | {:.4f} | {:.3f} | {:.3f} |'.format(
                seed, distance, low['f_move_median'], high['f_move_median'],
                low['f_iou_damage_rate'], high['f_iou_damage_rate']))
    lines.extend(['', 'Passed mechanisms: ' + (
        ', '.join(summary['passed_mechanisms'])
        if summary['passed_mechanisms'] else 'none'),
        '', 'This is mechanism evidence only. Lambda attenuation and KITTI AP require a separate frozen experiment.'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed_bundle', action='append', type=parse_seed_bundle,
                        required=True, help='Repeat twice: NAME=PROPOSALS_NPZ')
    parser.add_argument('--support_csv', type=Path, required=True,
                        help='VP-GP-P0 per_proposal.csv containing vp_count.')
    parser.add_argument('--kitti_root', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--gain_threshold', type=float, default=0.01)
    parser.add_argument('--small_needed_threshold', type=float, default=0.2)
    parser.add_argument('--point_cloud_range', type=float, nargs=6,
                        default=[0, -40, -3, 70.4, 40, 1])
    parser.add_argument('--max_frames', type=int, default=None)
    parser.add_argument('--validate_only', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    if len(args.seed_bundle) != 2 or len(set(name for name, _ in args.seed_bundle)) != 2:
        raise ValueError('exactly two uniquely named --seed_bundle values are required')
    exports = [(name, path.resolve(), load_export(path.resolve()))
               for name, path in args.seed_bundle]
    support = load_support(args.support_csv.resolve())
    info_path = args.kitti_root.resolve() / 'kitti_infos_val.pkl'
    if args.validate_only:
        result = {
            'status': 'ready' if info_path.is_file() else 'missing_required_inputs',
            'kitti_info': str(info_path),
            'support_row_count': len(support),
            'seed_bundles': [{'name': name, 'path': str(path),
                              'shape': list(export['valid'].shape)}
                             for name, path, export in exports],
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    info_index = load_info_index(info_path)
    rows, failures = [], []
    max_distance_error = 0.0
    max_fusion_iou_error = 0.0
    for seed_name, _, export in exports:
        frame_count = len(export['frame_id'])
        if args.max_frames is not None:
            frame_count = min(frame_count, args.max_frames)
        for frame_index in range(frame_count):
            frame_id = str(export['frame_id'][frame_index])
            selected = (export['valid'][frame_index]
                        & export['matched'][frame_index]
                        & np.isfinite(export['gain'][frame_index]))
            proposal_indices = np.flatnonzero(selected)
            if not len(proposal_indices):
                continue
            try:
                if frame_id not in info_index:
                    raise KeyError('frame is absent from kitti_infos_val.pkl')
                gt_boxes = frame_car_gt_boxes(
                    info_index[frame_id], args.point_cloud_range)
                gt_indices = export['gt_index'][frame_index, proposal_indices].astype(np.int64)
                if np.any(gt_indices < 0) or np.any(gt_indices >= len(gt_boxes)):
                    raise ValueError('export gt_index is outside reconstructed GT range')
                initial = export['initial_rois'][frame_index, proposal_indices]
                fusion = export['boxes_f'][frame_index, proposal_indices]
                p_boxes = export['boxes_p'][frame_index, proposal_indices]
                iou_initial = paired_iou(boxes_iou3d_cpu(initial, gt_boxes), gt_indices)
                iou_f_cpu = paired_iou(boxes_iou3d_cpu(fusion, gt_boxes), gt_indices)
                iou_p_cpu = paired_iou(boxes_iou3d_cpu(p_boxes, gt_boxes), gt_indices)
                expected_f = export['iou_f'][frame_index, proposal_indices]
                max_fusion_iou_error = max(
                    max_fusion_iou_error, float(np.max(np.abs(iou_f_cpu - expected_f))))
                for local_index, proposal_index in enumerate(proposal_indices):
                    gt = gt_boxes[gt_indices[local_index]]
                    exported_distance = float(export['distance'][frame_index, proposal_index])
                    distance_error = abs(float(np.linalg.norm(gt[:2])) - exported_distance)
                    max_distance_error = max(max_distance_error, distance_error)
                    key = (seed_name, frame_id, int(proposal_index))
                    if key not in support:
                        raise KeyError('missing vp_count support row: %s' % (key,))
                    f = correction_metrics(
                        initial[local_index, :2], fusion[local_index, :2], gt[:2],
                        min_needed=args.small_needed_threshold)
                    p = correction_metrics(
                        initial[local_index, :2], p_boxes[local_index, :2], gt[:2],
                        min_needed=args.small_needed_threshold)
                    row = {
                        'seed_name': seed_name,
                        'detector_seed': int(export['seed']),
                        'frame_id': frame_id,
                        'proposal_index': int(proposal_index),
                        'proposal_id': int(export['proposal_id'][frame_index, proposal_index]),
                        'gt_index': int(gt_indices[local_index]),
                        'distance_m': exported_distance,
                        'distance_slice': (DISTANCE_SLICES[0] if exported_distance < 15 else
                                           DISTANCE_SLICES[1] if exported_distance < 30 else
                                           DISTANCE_SLICES[2] if exported_distance < 45 else
                                           DISTANCE_SLICES[3]),
                        'vp_count': support[key],
                        'xy_gain': float(export['gain'][frame_index, proposal_index]),
                        'needed_xy_m': f['needed_xy_m'],
                        'small_needed': bool(f['needed_xy_m'] < args.small_needed_threshold),
                        'iou_initial': float(iou_initial[local_index]),
                        'iou_f': float(expected_f[local_index]),
                        'iou_p': float(iou_p_cpu[local_index]),
                        'f_iou_change_from_initial': float(
                            expected_f[local_index] - iou_initial[local_index]),
                        'p_iou_change_from_initial': float(
                            iou_p_cpu[local_index] - iou_initial[local_index]),
                    }
                    row.update({'f_' + name: value for name, value in f.items()
                                if name != 'needed_xy_m'})
                    row.update({'p_' + name: value for name, value in p.items()
                                if name != 'needed_xy_m'})
                    rows.append(row)
            except Exception as error:
                failures.append({'seed_name': seed_name, 'frame_id': frame_id,
                                 'reason': str(error)})
    if not rows:
        raise RuntimeError('no proposal rows produced')
    if max_distance_error > 1e-3:
        raise ValueError('GT alignment failed distance audit: max error=%g' % max_distance_error)
    if max_fusion_iou_error > 2e-3:
        raise ValueError('GT/IoU alignment failed: max Fusion IoU error=%g' %
                         max_fusion_iou_error)

    seed_names, quintiles, trends, small = analyze(rows, args.gain_threshold)
    gates = mechanism_gate(trends, seed_names)
    passed = [row['mechanism'] for row in gates if row['passes_directional_gate']]
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / 'per_proposal.csv', rows)
    write_csv(output_dir / 'support_quintiles.csv', quintiles)
    write_csv(output_dir / 'support_trends.csv', trends)
    write_csv(output_dir / 'small_needed_quintiles.csv', small)
    write_csv(output_dir / 'mechanism_gate.csv', gates)
    write_csv(output_dir / 'failed_frames.csv', failures)
    summary = {
        'status': 'complete' if not failures else 'partial',
        'experiment': 'VP-GP-P0.3',
        'seed_names': seed_names,
        'proposal_counts': {seed: sum(row['seed_name'] == seed for row in rows)
                            for seed in seed_names},
        'small_needed_counts': {seed: sum(
            row['seed_name'] == seed and row['small_needed'] for row in rows)
            for seed in seed_names},
        'small_needed_threshold_m': args.small_needed_threshold,
        'gain_threshold': args.gain_threshold,
        'max_gt_distance_audit_error_m': max_distance_error,
        'max_fusion_iou_audit_error': max_fusion_iou_error,
        'failed_frame_count': len(failures),
        'passed_mechanisms': passed,
        'overrefinement_supported': bool(passed),
        'scope': 'mechanism diagnosis only; no lambda selection or AP evaluation',
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, gates, trends, small, output_dir / 'report.md')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
