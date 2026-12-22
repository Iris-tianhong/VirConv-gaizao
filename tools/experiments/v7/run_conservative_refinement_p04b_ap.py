"""VP-GP-P0.4B: frozen five-split real-AP validation.

The intervention is fully frozen from P0.4A: lambda=0.75, low support is
distance-conditional calibration P20, and only Fusion XY residuals are
attenuated.  Each detector seed is calibrated and evaluated on its own five
frame splits.  Scores and all non-XY box parameters stay unchanged.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .diagnose_low_support_overrefinement import (
    DISTANCE_SLICES, boxes_iou3d_cpu, frame_car_gt_boxes, paired_iou,
)
from .export_all_proposal_geometry import sha256_file
from .run_frozen_geometry_policy import evaluate_baseline
from .run_multisplit_d4_robustness import (
    DEFAULT_SPLIT_SEEDS, make_frame_split, reproduce_reference_split,
    validate_frame_universe,
)


FROZEN_LAMBDA = 0.75
FROZEN_PERCENTILE = 20.0
IOU_THRESHOLD = 0.7


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_detection_row_extractor():
    # Delayed because the legacy V6 module imports dataclasses, which is not
    # available in the project's optional Python 3.6 analysis environment.
    from tools.experiments.v6.v6_quick_oracle import extract_detection_row
    return extract_detection_row


def validate_p04a(path):
    summary = read_json(path)
    if summary.get('status') != 'complete':
        raise ValueError('P0.4A result is not complete')
    if not summary.get('intervention_supported'):
        raise ValueError('P0.4A did not support intervention')
    passed = [float(value) for value in summary.get('passed_lambdas', [])]
    if passed != [FROZEN_LAMBDA]:
        raise ValueError('P0.4B requires P0.4A passed_lambdas == [0.75]')
    return summary


def load_seed_bundle(export_dir, count_dir):
    from tools.experiments.v6.v6_xy_route_eval import load_export

    export_dir = Path(export_dir)
    proposal_path = export_dir / 'proposals.npz'
    export = load_export(proposal_path)
    count_dir = Path(count_dir)
    summary = read_json(count_dir / 'summary.json')
    if summary.get('status') != 'complete':
        raise ValueError('VP-count sidecar is incomplete')
    if summary.get('scope') != 'all_valid_proposals_label_blind_exact_1p2_initial_box':
        raise ValueError('VP-count sidecar has the wrong scope')
    expected_hash = sha256_file(proposal_path)
    if summary.get('proposal_npz_sha256') != expected_hash:
        raise ValueError('VP-count sidecar belongs to another proposal export')
    sidecar_path = count_dir / 'all_proposal_vp_count_1p2.npz'
    with np.load(sidecar_path, allow_pickle=False) as data:
        required = ('frame_id', 'valid', 'processed_frame', 'vp_count',
                    'proposal_npz_sha256', 'selection_scale')
        missing = [name for name in required if name not in data.files]
        if missing:
            raise KeyError('VP-count sidecar misses: %s' % missing)
        sidecar = {name: data[name] for name in required}
    if not np.array_equal(sidecar['frame_id'].astype(str), export['frame_id'].astype(str)):
        raise ValueError('VP-count/proposal frame order mismatch')
    if not np.array_equal(sidecar['valid'], export['valid']):
        raise ValueError('VP-count/proposal validity mismatch')
    if not bool(np.all(sidecar['processed_frame'])):
        raise ValueError('VP-count sidecar does not cover every frame')
    if float(sidecar['selection_scale']) != 1.2:
        raise ValueError('VP-count sidecar does not use 1.2x initial boxes')
    counts = sidecar['vp_count'].astype(np.float64)
    if counts.shape != export['valid'].shape:
        raise ValueError('VP-count tensor shape mismatch')
    if np.any(counts[export['valid']] < 0):
        raise ValueError('valid proposal has missing VP count')
    counts[~export['valid']] = np.nan
    return {
        'export_dir': export_dir,
        'export': export,
        'vp_count': counts,
        'seed': int(export['seed']),
    }


def distance_labels(distances):
    distances = np.asarray(distances, dtype=np.float64)
    labels = np.empty(distances.shape, dtype=np.int8)
    labels[distances < 15] = 0
    labels[(distances >= 15) & (distances < 30)] = 1
    labels[(distances >= 30) & (distances < 45)] = 2
    labels[distances >= 45] = 3
    return labels


def calibrate_thresholds(bundle, counts, calibration_frames):
    export = bundle['export']
    frame_mask = np.isin(
        export['frame_id'].astype(str), np.asarray(calibration_frames).astype(str))
    selected = (frame_mask[:, None] & export['valid'] & export['matched']
                & np.isfinite(export['distance']) & np.isfinite(counts))
    labels = distance_labels(export['distance'])
    thresholds, rows = np.empty(4, dtype=np.float64), []
    for index, name in enumerate(DISTANCE_SLICES):
        values = counts[selected & (labels == index)]
        if len(values) < 20:
            raise ValueError('too few calibration objects in %s' % name)
        thresholds[index] = np.percentile(values, FROZEN_PERCENTILE)
        rows.append({
            'distance_slice': name,
            'calibration_matched_count': len(values),
            'p20_vp_count': float(thresholds[index]),
        })
    return thresholds, rows


def build_route(bundle, counts, thresholds, heldout_frames):
    export = bundle['export']
    frame_mask = np.isin(
        export['frame_id'].astype(str), np.asarray(heldout_frames).astype(str))
    proposal_distance = np.linalg.norm(export['initial_rois'][..., :2], axis=2)
    labels = distance_labels(proposal_distance)
    per_proposal_threshold = thresholds[labels]
    return (frame_mask[:, None] & export['valid'] & np.isfinite(counts)
            & (counts < per_proposal_threshold))


def attenuated_boxes(export, route):
    route = np.asarray(route, dtype=bool)
    if route.shape != export['valid'].shape or np.any(route & ~export['valid']):
        raise ValueError('route must align with valid proposals')
    boxes = np.asarray(export['boxes_f'], dtype=np.float32).copy()
    initial = np.asarray(export['initial_rois'], dtype=np.float32)
    boxes[route, :2] = (initial[route, :2]
                        + FROZEN_LAMBDA
                        * (boxes[route, :2] - initial[route, :2]))
    if not np.allclose(
            boxes[..., 2:], export['boxes_f'][..., 2:],
            atol=0.0, rtol=0.0, equal_nan=True):
        raise ValueError('non-XY parameters changed')
    return boxes


def wbf_survivors(scores, boxes, iou_threshold, retain_low, score_threshold):
    """Reproduce VirConv WBF control flow and return surviving input indices."""
    from pcdet.ops.iou3d_nms import iou3d_nms_utils

    scores = np.asarray(scores, dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32).copy()
    if not len(scores):
        return set()
    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    sorted_boxes = boxes[order]
    sorted_boxes[:, 6] = ((sorted_boxes[:, 6] + np.pi) % (2 * np.pi)) - np.pi
    cluster_boxes, cluster_scores, representatives = [], [], []
    extra_survivors = []
    for position, box in enumerate(sorted_boxes):
        score = sorted_scores[position]
        original_index = int(order[position])
        if not cluster_boxes:
            cluster_boxes.append(box.copy())
            cluster_scores.append([float(score)])
            representatives.append(original_index)
            continue
        merged = np.asarray(cluster_boxes, dtype=np.float32).reshape(-1, 7)
        ious = np.asarray(iou3d_nms_utils.boxes_bev_iou_cpu(
            np.asarray([box], dtype=np.float32), merged))[0]
        argmax = int(np.argmax(ious))
        max_iou = float(ious[argmax])
        if max_iou >= iou_threshold:
            cluster_scores[argmax].append(float(score))
        elif (0.1 <= max_iou < iou_threshold and score > score_threshold
              and retain_low):
            if max(cluster_scores[argmax]) - score < 0.2:
                extra_survivors.append(original_index)
        elif 0.03 <= max_iou < 0.1 and retain_low:
            continue
        elif (not retain_low) and 0.03 <= max_iou < iou_threshold:
            continue
        else:
            cluster_boxes.append(box.copy())
            cluster_scores.append([float(score)])
            representatives.append(original_index)
    return set(representatives + extra_survivors)


def evaluate_boxes(dataset, post, info_positions, export, frames, boxes):
    import torch
    from tools.experiments.v6.run_v6_quick_oracle import evaluate_annotations

    annotations, processed_indices = [], []
    diagnostics = {
        'pre_wbf_count': 0, 'post_wbf_count': 0,
        'survivor_keys': set(),
    }
    export_positions = {
        str(frame): index for index, frame in enumerate(export['frame_id'])
    }
    score_threshold = float(post.SCORE_THRESH)
    iou_threshold = float(post.get('IoU', .85))
    retain_low = bool(post.get('RL', False))
    for raw_frame in frames:
        frame_id = str(raw_frame)
        export_index = export_positions[frame_id]
        scores = np.asarray(
            export['scores_f_inference'][export_index], dtype=np.float32)
        score_mask = scores > score_threshold
        proposal_indices = np.flatnonzero(score_mask)
        selected_scores = scores[score_mask]
        selected_boxes = boxes[export_index][score_mask].astype(np.float32, copy=True)
        survivors = wbf_survivors(
            selected_scores, selected_boxes, iou_threshold,
            retain_low, score_threshold)
        diagnostics['pre_wbf_count'] += len(proposal_indices)
        diagnostics['post_wbf_count'] += len(survivors)
        diagnostics['survivor_keys'].update(
            (frame_id, int(proposal_indices[index])) for index in survivors)
        box_dict = {
            'pred_boxes': torch.from_numpy(selected_boxes),
            'pred_scores': torch.from_numpy(selected_scores),
            'pred_labels': torch.ones(len(selected_scores), dtype=torch.long),
            'WBF': True,
            'IoU': iou_threshold,
            'RL': retain_low,
            'SCORE_THRESH': score_threshold,
        }
        info_index = info_positions[frame_id]
        info = dataset.kitti_infos[info_index]
        batch = {
            'frame_id': [frame_id],
            'calib': [dataset.get_calib(frame_id)],
            'image_shape': [info['image']['image_shape']],
        }
        annotation = dataset.generate_prediction_dicts(
            batch, [box_dict], dataset.class_names, output_path=None)[0]
        if len(annotation['score']) != len(survivors):
            raise ValueError('WBF survivor simulator does not match actual WBF count')
        annotations.append(annotation)
        processed_indices.append(info_index)
    result_text, result_dict = evaluate_annotations(
        dataset, annotations, processed_indices)
    return result_text, result_dict, annotations, diagnostics


def critical_diagnostics(dataset, info_positions, bundle, frames, route, boxes):
    export = bundle['export']
    frame_set = set(str(value) for value in frames)
    rescue = damage = routed_matched = 0
    max_iou_error = 0.0
    point_cloud_range = np.asarray([0, -40, -3, 70.4, 40, 1], dtype=np.float32)
    for frame_index, raw_frame in enumerate(export['frame_id']):
        frame_id = str(raw_frame)
        if frame_id not in frame_set:
            continue
        selected = route[frame_index] & export['matched'][frame_index]
        proposal_indices = np.flatnonzero(selected)
        if not len(proposal_indices):
            continue
        info = dataset.kitti_infos[info_positions[frame_id]]
        gt_boxes = frame_car_gt_boxes(info, point_cloud_range)
        gt_indices = export['gt_index'][frame_index, proposal_indices].astype(np.int64)
        iou_lambda = paired_iou(
            boxes_iou3d_cpu(boxes[frame_index, proposal_indices], gt_boxes),
            gt_indices)
        iou_f = export['iou_f'][frame_index, proposal_indices]
        routed_matched += len(proposal_indices)
        rescue += int(np.count_nonzero(
            (iou_f < IOU_THRESHOLD) & (iou_lambda >= IOU_THRESHOLD)))
        damage += int(np.count_nonzero(
            (iou_f >= IOU_THRESHOLD) & (iou_lambda < IOU_THRESHOLD)))
        if FROZEN_LAMBDA == 1.0:
            max_iou_error = max(
                max_iou_error, float(np.max(np.abs(iou_lambda - iou_f))))
    return {
        'modified_matched_count': routed_matched,
        'critical_rescue_count': rescue,
        'critical_damage_count': damage,
        'critical_net_count': rescue - damage,
        'critical_iou_audit_error': max_iou_error,
    }


def survival_diagnostics(export, frames, route, baseline_diag, intervention_diag):
    baseline = baseline_diag['survivor_keys']
    intervention = intervention_diag['survivor_keys']
    changed = baseline.symmetric_difference(intervention)
    positions = {str(frame): index for index, frame in enumerate(export['frame_id'])}
    changed_matched = 0
    for frame_id, proposal_index in changed:
        changed_matched += int(export['matched'][positions[frame_id], proposal_index])
    frame_mask = np.isin(export['frame_id'].astype(str), np.asarray(frames).astype(str))
    valid = frame_mask[:, None] & export['valid']
    modified = route & valid
    return {
        'modified_valid_count': int(modified.sum()),
        'valid_proposal_count': int(valid.sum()),
        'modified_rate_all_valid': float(modified.sum() / valid.sum()),
        'pre_wbf_count_baseline': baseline_diag['pre_wbf_count'],
        'pre_wbf_count_intervention': intervention_diag['pre_wbf_count'],
        'post_wbf_count_baseline': baseline_diag['post_wbf_count'],
        'post_wbf_count_intervention': intervention_diag['post_wbf_count'],
        'post_wbf_count_delta': (
            intervention_diag['post_wbf_count'] - baseline_diag['post_wbf_count']),
        'wbf_survival_changed_count': len(changed),
        'wbf_survival_changed_matched_count': changed_matched,
        'wbf_survival_changed_unmatched_count': len(changed) - changed_matched,
    }


def aggregate(rows):
    output = []
    for seed_name in sorted(set(row['seed_name'] for row in rows)):
        items = [row for row in rows if row['seed_name'] == seed_name]
        easy = np.asarray([row['delta_3d_easy'] for row in items])
        moderate = np.asarray([row['delta_3d_moderate'] for row in items])
        hard = np.asarray([row['delta_3d_hard'] for row in items])
        output.append({
            'seed_name': seed_name,
            'detector_seed': items[0]['detector_seed'],
            'split_count': len(items),
            'easy_mean': float(easy.mean()),
            'easy_std': float(easy.std(ddof=1)),
            'easy_positive': int((easy > 0).sum()),
            'moderate_mean': float(moderate.mean()),
            'moderate_std': float(moderate.std(ddof=1)),
            'moderate_positive': int((moderate > 0).sum()),
            'hard_mean': float(hard.mean()),
            'hard_std': float(hard.std(ddof=1)),
            'hard_positive': int((hard > 0).sum()),
            'modified_rate_mean': float(np.mean([
                row['modified_rate_all_valid'] for row in items])),
            'critical_net_sum': int(sum(row['critical_net_count'] for row in items)),
            'wbf_survival_changed_mean': float(np.mean([
                row['wbf_survival_changed_count'] for row in items])),
        })
    return output


def decide_gate(rows, aggregates):
    moderate = np.asarray([row['delta_3d_moderate'] for row in rows])
    hard = np.asarray([row['delta_3d_hard'] for row in rows])
    positive = int((moderate > 0).sum())
    both_mod_mean = all(row['moderate_mean'] > 0 for row in aggregates)
    both_hard_nonnegative = all(row['hard_mean'] >= 0 for row in aggregates)
    if both_mod_mean and both_hard_nonnegative and positive >= 8:
        decision = 'strong_pass'
    elif float(moderate.mean()) > 0 and 6 <= positive <= 7:
        decision = 'weak_pass'
    else:
        decision = 'no_go'
    return {
        'decision': decision,
        'comparison_count': len(rows),
        'moderate_mean': float(moderate.mean()),
        'moderate_positive_count': positive,
        'hard_mean': float(hard.mean()),
        'hard_positive_count': int((hard > 0).sum()),
        'both_seed_moderate_mean_positive': bool(both_mod_mean),
        'both_seed_hard_mean_nonnegative': bool(both_hard_nonnegative),
    }


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(summary, path):
    lines = [
        '# VP-GP-P0.4B frozen five-split KITTI AP', '',
        '- Frozen lambda: 0.75',
        '- Frozen low-support rule: calibration matched-object P20 by distance slice',
        '- Held-out routing uses only initial proposal distance and all-proposal VP count.', '',
        '| Seed | Mean Easy | Mean Mod | Mod positive | Mean Hard | Hard positive | Modified | Critical net |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in summary['aggregate']:
        lines.append('| {seed_name} | {easy_mean:+.4f} | {moderate_mean:+.4f} | {moderate_positive}/{split_count} | {hard_mean:+.4f} | {hard_positive}/{split_count} | {modified_rate_mean:.2%} | {critical_net_sum:+d} |'.format(**row))
    gate = summary['gate']
    lines.extend([
        '', 'Overall Moderate: {:+.4f}, positive {}/{}.'.format(
            gate['moderate_mean'], gate['moderate_positive_count'],
            gate['comparison_count']),
        'Overall Hard: {:+.4f}, positive {}/{}.'.format(
            gate['hard_mean'], gate['hard_positive_count'],
            gate['comparison_count']),
        '', 'Decision: **{}**'.format(gate['decision']),
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed_bundle', action='append', required=True,
                        help='Repeat twice: NAME=EXPORT_DIR=VP_COUNT_DIR')
    parser.add_argument('--reference_split', type=Path, required=True)
    parser.add_argument('--p04a_summary', type=Path, required=True)
    parser.add_argument('--cfg_file', default='tools/cfgs/models/kitti/VirConv-T.yaml')
    parser.add_argument('--output_dir', type=Path, required=True)
    return parser.parse_args()


def parse_bundle(text):
    parts = text.split('=', 2)
    if len(parts) != 3:
        raise ValueError('seed bundle must be NAME=EXPORT_DIR=VP_COUNT_DIR')
    return parts[0], Path(parts[1]), Path(parts[2])


def main():
    args = parse_args()
    validate_p04a(args.p04a_summary)
    parsed = [parse_bundle(value) for value in args.seed_bundle]
    if len(parsed) != 2 or len(set(item[0] for item in parsed)) != 2:
        raise ValueError('exactly two uniquely named seed bundles are required')
    bundles = {
        name: load_seed_bundle(export_dir, geometry_dir)
        for name, export_dir, geometry_dir in parsed
    }
    frame_ids = validate_frame_universe(bundles)
    reference_hash = reproduce_reference_split(
        frame_ids, args.reference_split, set(DEFAULT_SPLIT_SEEDS))
    counts = {name: bundle['vp_count'] for name, bundle in bundles.items()}

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    from pcdet.utils import common_utils
    logger = common_utils.create_logger(output_dir / 'run.log', rank=0)
    extract_detection_row = load_detection_row_extractor()
    from tools.experiments.v6.v6_xy_route_eval import build_eval_context
    dataset, post, info_positions = build_eval_context(args.cfg_file, logger)

    rows, threshold_rows = [], []
    for split_seed in DEFAULT_SPLIT_SEEDS:
        split = make_frame_split(frame_ids, split_seed)
        for seed_name, bundle in bundles.items():
            export = bundle['export']
            thresholds, threshold_details = calibrate_thresholds(
                bundle, counts[seed_name], split['calibration'])
            for item in threshold_details:
                threshold_rows.append({
                    'split_seed': split_seed,
                    'seed_name': seed_name,
                    **item,
                })
            route = build_route(
                bundle, counts[seed_name], thresholds, split['held_out'])
            boxes = attenuated_boxes(export, route)
            baseline, equivalence = evaluate_baseline(
                dataset, post, info_positions, bundle, split['held_out'])
            if max(equivalence.values()) >= 0.001:
                raise ValueError('offline baseline equivalence failed')
            baseline_text, baseline_raw, _, baseline_diag = evaluate_boxes(
                dataset, post, info_positions, export, split['held_out'],
                np.asarray(export['boxes_f'], dtype=np.float32).copy())
            baseline_recomputed = extract_detection_row(baseline_raw)
            for key in ('3d_easy', '3d_moderate', '3d_hard'):
                if abs(baseline_recomputed[key] - baseline[key]) >= 1e-6:
                    raise ValueError('custom baseline AP mismatch for %s' % key)
            result_text, raw_result, _, intervention_diag = evaluate_boxes(
                dataset, post, info_positions, export, split['held_out'], boxes)
            metric = extract_detection_row(raw_result)
            survival = survival_diagnostics(
                export, split['held_out'], route,
                baseline_diag, intervention_diag)
            critical = critical_diagnostics(
                dataset, info_positions, bundle, split['held_out'], route, boxes)
            row = {
                'split_seed': split_seed,
                'split_sha256': split['sha256'],
                'seed_name': seed_name,
                'detector_seed': bundle['seed'],
                'baseline_3d_easy': baseline['3d_easy'],
                'baseline_3d_moderate': baseline['3d_moderate'],
                'baseline_3d_hard': baseline['3d_hard'],
                'intervention_3d_easy': metric['3d_easy'],
                'intervention_3d_moderate': metric['3d_moderate'],
                'intervention_3d_hard': metric['3d_hard'],
                'delta_3d_easy': metric['3d_easy'] - baseline['3d_easy'],
                'delta_3d_moderate': metric['3d_moderate'] - baseline['3d_moderate'],
                'delta_3d_hard': metric['3d_hard'] - baseline['3d_hard'],
                **survival,
                **critical,
            }
            rows.append(row)
            prefix = '{}_{}'.format(split_seed, seed_name)
            (output_dir / (prefix + '_baseline.txt')).write_text(
                baseline_text, encoding='utf-8')
            (output_dir / (prefix + '_intervention.txt')).write_text(
                result_text, encoding='utf-8')

    aggregates = aggregate(rows)
    gate = decide_gate(rows, aggregates)
    summary = {
        'status': 'complete',
        'experiment': 'VP-GP-P0.4B',
        'scope': 'frozen five-split real KITTI AP with original WBF',
        'split_seeds': list(DEFAULT_SPLIT_SEEDS),
        'reference_split_sha256': reference_hash,
        'lambda': FROZEN_LAMBDA,
        'low_support_percentile': FROZEN_PERCENTILE,
        'distance_slices': list(DISTANCE_SLICES),
        'aggregate': aggregates,
        'gate': gate,
        'rows': rows,
    }
    write_csv(output_dir / 'per_split_metrics.csv', rows)
    write_csv(output_dir / 'calibration_thresholds.csv', threshold_rows)
    write_csv(output_dir / 'aggregate.csv', aggregates)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, output_dir / 'report.md')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
