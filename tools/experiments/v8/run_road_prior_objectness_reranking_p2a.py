"""VP-GP-P2A: frozen road-prior score re-ranking with real KITTI AP.

Logistic models are fitted on explore-train frames.  Calibration frames alone
define low-low support and select alpha.  Held-out frames are evaluated once
with unchanged boxes and the original VirConv WBF/KITTI evaluator.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tools.experiments.v7.run_conservative_refinement_p04b_ap import (
    load_detection_row_extractor, wbf_survivors)
from tools.experiments.v7.run_frozen_geometry_policy import evaluate_baseline
from tools.experiments.v7.run_multisplit_d4_robustness import (
    DEFAULT_SPLIT_SEEDS, make_frame_split, reproduce_reference_split,
    validate_frame_universe)
from .run_road_relative_sparse_evidence_p1 import (
    MODEL_FEATURES, calibrate_matching_edges, calibrate_support, cohort_rows,
    feature_matrix, fit_preprocessor, frame_mask, load_bundle as load_p1_bundle,
    support_mask, transform)


POLICIES = ('raw_z', 'road_relative')
ALPHAS = (0.25, 0.5, 1.0)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def parse_bundle(value):
    parts = value.split('=', 2)
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError(
            'expected NAME=EXPORT_DIR=FEATURE_DIR')
    return parts[0], Path(parts[1]), Path(parts[2])


def validate_p1_summary(path):
    summary = read_json(path)
    if summary.get('status') != 'complete' or summary.get('experiment') != 'VP-GP-P1':
        raise ValueError('P2A requires a complete VP-GP-P1 summary')
    gate = summary.get('gate', {})
    if gate.get('decision') != 'go':
        raise ValueError('P2A requires VP-GP-P1 gate decision == go')
    criteria = gate.get('criteria', {})
    if not criteria or not all(criteria.values()):
        raise ValueError('P2A requires all preregistered P1 criteria to pass')
    return summary


def load_bundle(export_dir, feature_dir):
    export_dir = Path(export_dir).resolve()
    proposal_path = export_dir / 'proposals.npz'
    p1 = load_p1_bundle(proposal_path, feature_dir)
    with np.load(proposal_path, allow_pickle=False) as data:
        full_export = {name: data[name] for name in data.files}
    if not np.array_equal(full_export['valid'], p1['export']['valid']):
        raise ValueError('full and P1 exports disagree')
    p1['export'] = full_export
    p1['export_dir'] = export_dir
    p1['seed'] = int(full_export['seed'])
    return p1


def fit_logistic_models(bundle, train_frames, low_low, split_seed):
    from sklearn.linear_model import LogisticRegression

    score_edges, volume_edges = calibrate_matching_edges(
        bundle, train_frames, low_low)
    cohort = cohort_rows(
        bundle, train_frames, low_low, score_edges, volume_edges,
        '%d:p2a:train' % split_seed)
    models, logits = {}, {}
    for model_name in ('M0_base', 'M1_raw_z', 'M2_road_relative'):
        names = MODEL_FEATURES[model_name]
        train_x = feature_matrix(bundle, cohort, names)
        preprocessor = fit_preprocessor(train_x)
        model = LogisticRegression(
            C=1.0, class_weight='balanced', max_iter=2000,
            solver='liblinear', random_state=split_seed)
        model.fit(transform(train_x, preprocessor), cohort['labels'])
        indices = [bundle['feature_index'][name] for name in names]
        matrix = bundle['sidecar']['features'][..., indices]
        flat = matrix.reshape(-1, len(indices))
        decision = model.decision_function(
            transform(flat, preprocessor)).reshape(bundle['export']['valid'].shape)
        logits[model_name] = decision
        models[model_name] = {
            'feature_names': list(names),
            'median': preprocessor[0].tolist(),
            'mean': preprocessor[1].tolist(),
            'scale': preprocessor[2].tolist(),
            'coefficients': model.coef_[0].tolist(),
            'intercept': float(model.intercept_[0]),
            'train_count': int(len(cohort['labels'])),
            'train_positive_count': int(cohort['labels'].sum()),
        }
    residuals = {
        'raw_z': logits['M1_raw_z'] - logits['M0_base'],
        'road_relative': logits['M2_road_relative'] - logits['M0_base'],
    }
    return models, residuals, cohort


def build_far_low_low_route(bundle, low_low, frames):
    export = bundle['export']
    selected_frames = frame_mask(export['frame_id'], frames)[:, None]
    distance = np.linalg.norm(export['initial_rois'][..., :2], axis=2)
    return export['valid'] & selected_frames & low_low & (distance >= 30.0)


def sigmoid(values):
    values = np.asarray(values, dtype=np.float64)
    result = np.empty(values.shape, dtype=np.float64)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_value = np.exp(values[~positive])
    result[~positive] = exp_value / (1.0 + exp_value)
    return result


def rerank_scores(original_scores, route, residual, alpha):
    original = np.asarray(original_scores, dtype=np.float64)
    route = np.asarray(route, dtype=bool)
    residual = np.asarray(residual, dtype=np.float64)
    if not (original.shape == route.shape == residual.shape):
        raise ValueError('score, route, and residual tensors must align')
    clipped = np.clip(original[route], 1e-6, 1.0 - 1e-6)
    detector_logit = np.log(clipped / (1.0 - clipped))
    output = original.copy()
    output[route] = sigmoid(detector_logit + float(alpha) * residual[route])
    if not np.array_equal(output[~route], original[~route]):
        raise ValueError('re-ranking changed an ineligible score')
    return output.astype(np.float32)


def proposal_average_precision(export, frames, scores):
    from sklearn.metrics import average_precision_score
    selected = (frame_mask(export['frame_id'], frames)[:, None]
                & export['valid'])
    labels = export['matched'][selected].astype(np.int64)
    return float(average_precision_score(labels, scores[selected]))


def calibrate_alpha(bundle, calibration_frames, route, residual, alphas):
    export = bundle['export']
    original = np.asarray(export['scores_f_inference'], dtype=np.float32)
    rows = []
    for alpha in sorted(alphas):
        scores = rerank_scores(original, route, residual, alpha)
        rows.append({
            'alpha': float(alpha),
            'proposal_auprc': proposal_average_precision(
                export, calibration_frames, scores),
        })
    # Frozen tie-break: maximum deployment-prevalence proposal AUPRC, then
    # smaller alpha.  Held-out KITTI AP never participates in this choice.
    best = sorted(rows, key=lambda row: (-row['proposal_auprc'], row['alpha']))[0]
    return best['alpha'], rows


def evaluate_scores(dataset, post, info_positions, export, frames, scores):
    import torch
    from tools.experiments.v6.run_v6_quick_oracle import evaluate_annotations

    boxes = np.asarray(export['boxes_f'], dtype=np.float32)
    if boxes.shape != export['boxes_f'].shape or not np.allclose(
            boxes, np.asarray(export['boxes_f'], dtype=np.float32),
            atol=0.0, rtol=0.0, equal_nan=True):
        raise ValueError('box invariance audit failed')
    annotations, processed_indices = [], []
    diagnostics = {'pre_wbf_count': 0, 'post_wbf_count': 0,
                   'survivor_keys': set()}
    positions = {str(frame): index for index, frame in enumerate(export['frame_id'])}
    score_threshold = float(post.SCORE_THRESH)
    iou_threshold = float(post.get('IoU', .85))
    retain_low = bool(post.get('RL', False))
    for raw_frame in frames:
        frame_id = str(raw_frame)
        export_index = positions[frame_id]
        frame_scores = np.asarray(scores[export_index], dtype=np.float32)
        score_mask = frame_scores > score_threshold
        proposal_indices = np.flatnonzero(score_mask)
        selected_scores = frame_scores[score_mask]
        selected_boxes = boxes[export_index][score_mask].copy()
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
            'WBF': True, 'IoU': iou_threshold, 'RL': retain_low,
            'SCORE_THRESH': score_threshold,
        }
        info_index = info_positions[frame_id]
        info = dataset.kitti_infos[info_index]
        batch = {
            'frame_id': [frame_id], 'calib': [dataset.get_calib(frame_id)],
            'image_shape': [info['image']['image_shape']],
        }
        annotation = dataset.generate_prediction_dicts(
            batch, [box_dict], dataset.class_names, output_path=None)[0]
        if len(annotation['score']) != len(survivors):
            raise ValueError('WBF survivor simulator does not match actual WBF count')
        annotations.append(annotation)
        processed_indices.append(info_index)
    text, result = evaluate_annotations(dataset, annotations, processed_indices)
    return text, result, diagnostics


def score_diagnostics(export, frames, route, residual, original, modified,
                      baseline_diag, intervention_diag):
    selected_frames = frame_mask(export['frame_id'], frames)[:, None]
    eligible = route & selected_frames & export['valid']
    matched = eligible & export['matched']
    background = eligible & ~export['matched']
    changed_survival = baseline_diag['survivor_keys'].symmetric_difference(
        intervention_diag['survivor_keys'])
    positions = {str(frame): index for index, frame in enumerate(export['frame_id'])}
    changed_matched = sum(
        int(export['matched'][positions[frame], proposal])
        for frame, proposal in changed_survival)
    def median(values):
        return float(np.median(values)) if len(values) else None
    from sklearn.metrics import average_precision_score
    labels = export['matched'][eligible].astype(np.int64)
    return {
        'eligible_count': int(eligible.sum()),
        'eligible_rate_all_valid': float(eligible.sum() / (
            (selected_frames & export['valid']).sum())),
        'eligible_matched_count': int(matched.sum()),
        'eligible_background_count': int(background.sum()),
        'median_residual_matched': median(residual[matched]),
        'median_residual_background': median(residual[background]),
        'median_score_delta_matched': median((modified - original)[matched]),
        'median_score_delta_background': median((modified - original)[background]),
        'eligible_auprc_baseline': (float(average_precision_score(
            labels, original[eligible])) if len(np.unique(labels)) == 2 else None),
        'eligible_auprc_intervention': (float(average_precision_score(
            labels, modified[eligible])) if len(np.unique(labels)) == 2 else None),
        'pre_wbf_count': intervention_diag['pre_wbf_count'],
        'post_wbf_count': intervention_diag['post_wbf_count'],
        'post_wbf_count_delta': (intervention_diag['post_wbf_count']
                                 - baseline_diag['post_wbf_count']),
        'wbf_survival_changed_count': len(changed_survival),
        'wbf_survival_changed_matched_count': int(changed_matched),
        'wbf_survival_changed_background_count': int(
            len(changed_survival) - changed_matched),
    }


def aggregate(rows):
    output = []
    for seed_name in sorted(set(row['seed_name'] for row in rows)):
        for policy in POLICIES:
            items = [row for row in rows
                     if row['seed_name'] == seed_name and row['policy'] == policy]
            mod = np.asarray([row['delta_3d_moderate'] for row in items])
            hard = np.asarray([row['delta_3d_hard'] for row in items])
            output.append({
                'seed_name': seed_name, 'policy': policy,
                'split_count': len(items),
                'moderate_mean': float(mod.mean()),
                'moderate_std': float(mod.std(ddof=1)),
                'moderate_positive': int((mod > 0).sum()),
                'hard_mean': float(hard.mean()),
                'hard_std': float(hard.std(ddof=1)),
                'hard_positive': int((hard > 0).sum()),
                'eligible_rate_mean': float(np.mean([
                    item['eligible_rate_all_valid'] for item in items])),
                'eligible_auprc_delta_mean': float(np.mean([
                    item['eligible_auprc_intervention']
                    - item['eligible_auprc_baseline'] for item in items])),
                'wbf_survival_changed_mean': float(np.mean([
                    item['wbf_survival_changed_count'] for item in items])),
            })
    return output


def decide_gate(rows, aggregates):
    road_rows = [row for row in rows if row['policy'] == 'road_relative']
    raw_index = {(row['split_seed'], row['seed_name']): row for row in rows
                 if row['policy'] == 'raw_z'}
    road_agg = {row['seed_name']: row for row in aggregates
                if row['policy'] == 'road_relative'}
    raw_agg = {row['seed_name']: row for row in aggregates
               if row['policy'] == 'raw_z'}
    both_mod_positive = all(row['moderate_mean'] > 0 for row in road_agg.values())
    mod_positive_count = sum(row['delta_3d_moderate'] > 0 for row in road_rows)
    hard_nonnegative = all(row['hard_mean'] >= 0 for row in road_agg.values())
    road_gt_raw_mean = all(
        road_agg[name]['moderate_mean'] > raw_agg[name]['moderate_mean']
        for name in road_agg)
    road_gt_raw_pairs = sum(
        row['delta_3d_moderate']
        > raw_index[(row['split_seed'], row['seed_name'])]['delta_3d_moderate']
        for row in road_rows)
    road_objectness_better = all(
        road_agg[name]['eligible_auprc_delta_mean']
        > raw_agg[name]['eligible_auprc_delta_mean'] for name in road_agg)
    strong = (both_mod_positive and mod_positive_count >= 8
              and hard_nonnegative
              and (road_gt_raw_mean and road_gt_raw_pairs >= 7
                   or road_objectness_better))
    return {
        'decision': 'strong_pass' if strong else 'no_go',
        'comparison_count': len(road_rows),
        'road_moderate_positive_count': int(mod_positive_count),
        'both_seed_road_moderate_mean_positive': bool(both_mod_positive),
        'both_seed_road_hard_mean_nonnegative': bool(hard_nonnegative),
        'road_gt_raw_moderate_mean_both_seeds': bool(road_gt_raw_mean),
        'road_gt_raw_moderate_pair_count': int(road_gt_raw_pairs),
        'road_gt_raw_eligible_auprc_both_seeds': bool(road_objectness_better),
    }


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(summary, path):
    lines = [
        '# VP-GP-P2A Road-Prior Objectness Re-ranking', '',
        'Decision: **%s**' % summary['gate']['decision'], '',
        '- Boxes: bitwise unchanged Fusion boxes',
        '- Eligibility: distance >= 30m and calibration-distance-bin VP/LiDAR count < P20',
        '- Alpha candidates: 0.25, 0.5, 1.0; selected by calibration deployment-prevalence proposal AUPRC',
        '- Held-out post-processing: original VirConv WBF and KITTI evaluation', '',
        '| Seed | Policy | Mod mean | Mod positive | Hard mean | Eligible rate | Eligible AUPRC delta |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for row in summary['aggregate']:
        lines.append('| {seed_name} | {policy} | {moderate_mean:+.4f} | '
                     '{moderate_positive}/{split_count} | {hard_mean:+.4f} | '
                     '{eligible_rate_mean:.2%} | {eligible_auprc_delta_mean:+.4f} |'.format(**row))
    lines.extend(['', '## Gate', ''])
    for key, value in summary['gate'].items():
        lines.append('- %s: %s' % (key, value))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed_bundle', action='append', type=parse_bundle,
                        required=True)
    parser.add_argument('--p1_summary', type=Path, required=True)
    parser.add_argument('--reference_split', type=Path, required=True)
    parser.add_argument('--cfg_file', default='tools/cfgs/models/kitti/VirConv-T.yaml')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--alphas', type=float, nargs='+', default=list(ALPHAS))
    parser.add_argument('--validate_only', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    validate_p1_summary(args.p1_summary)
    alphas = tuple(sorted(set(float(value) for value in args.alphas)))
    if alphas != ALPHAS:
        raise ValueError('P2A alpha candidates are frozen to %s' % (ALPHAS,))
    if len(args.seed_bundle) != 2 or len(set(item[0] for item in args.seed_bundle)) != 2:
        raise ValueError('exactly two uniquely named seed bundles are required')
    bundles = {name: load_bundle(export_dir, feature_dir)
               for name, export_dir, feature_dir in args.seed_bundle}
    frame_ids = validate_frame_universe(bundles)
    reference_hash = reproduce_reference_split(
        frame_ids, args.reference_split, set(DEFAULT_SPLIT_SEEDS))

    if args.validate_only:
        split = make_frame_split(frame_ids, DEFAULT_SPLIT_SEEDS[0])
        checks = []
        for seed_name, bundle in bundles.items():
            thresholds = calibrate_support(bundle, split['calibration'], 20.0)
            low_low = support_mask(bundle, thresholds)
            route = build_far_low_low_route(bundle, low_low, split['calibration'])
            valid = (frame_mask(bundle['export']['frame_id'], split['calibration'])[:, None]
                     & bundle['export']['valid'])
            checks.append({
                'seed_name': seed_name,
                'calibration_valid_count': int(valid.sum()),
                'calibration_eligible_count': int(route.sum()),
                'calibration_eligible_rate': float(route.sum() / valid.sum()),
            })
        print(json.dumps({
            'status': 'ready', 'experiment': 'VP-GP-P2A',
            'reference_split_sha256': reference_hash,
            'checks': checks,
        }, ensure_ascii=False, indent=2))
        return

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    from pcdet.utils import common_utils
    logger = common_utils.create_logger(output_dir / 'run.log', rank=0)
    from tools.experiments.v6.v6_xy_route_eval import build_eval_context
    dataset, post, info_positions = build_eval_context(args.cfg_file, logger)
    extract_detection_row = load_detection_row_extractor()

    rows, alpha_rows, threshold_rows, model_rows = [], [], [], []
    coefficient_rows = []
    for split_seed in DEFAULT_SPLIT_SEEDS:
        print('[VP-GP-P2A] split_seed=%d' % split_seed, flush=True)
        split = make_frame_split(frame_ids, split_seed)
        for seed_name, bundle in bundles.items():
            print('[VP-GP-P2A] seed=%s' % seed_name, flush=True)
            export = bundle['export']
            thresholds = calibrate_support(bundle, split['calibration'], 20.0)
            for item in thresholds:
                threshold_rows.append({'split_seed': split_seed,
                                       'seed_name': seed_name, **item})
            low_low = support_mask(bundle, thresholds)
            models, residuals, train_cohort = fit_logistic_models(
                bundle, split['explore_train'], low_low, split_seed)
            for model_name, model in models.items():
                model_rows.append({
                    'split_seed': split_seed, 'seed_name': seed_name,
                    'model': model_name, 'train_count': model['train_count'],
                    'train_positive_count': model['train_positive_count'],
                    'intercept': model['intercept'],
                })
                for feature, coefficient in zip(
                        model['feature_names'], model['coefficients']):
                    coefficient_rows.append({
                        'split_seed': split_seed, 'seed_name': seed_name,
                        'model': model_name, 'feature': feature,
                        'coefficient': coefficient,
                    })
            calibration_route = build_far_low_low_route(
                bundle, low_low, split['calibration'])
            heldout_route = build_far_low_low_route(
                bundle, low_low, split['held_out'])

            chosen, policy_scores = {}, {}
            for policy in POLICIES:
                alpha, candidates = calibrate_alpha(
                    bundle, split['calibration'], calibration_route,
                    residuals[policy], alphas)
                chosen[policy] = alpha
                for candidate in candidates:
                    alpha_rows.append({
                        'split_seed': split_seed, 'seed_name': seed_name,
                        'policy': policy, 'selected': candidate['alpha'] == alpha,
                        'calibration_eligible_count': int(calibration_route.sum()),
                        'calibration_eligible_rate': float(
                            calibration_route.sum() / (
                                frame_mask(export['frame_id'], split['calibration'])[:, None]
                                & export['valid']).sum()),
                        **candidate,
                    })
                policy_scores[policy] = rerank_scores(
                    export['scores_f_inference'], heldout_route,
                    residuals[policy], alpha)

            baseline, equivalence = evaluate_baseline(
                dataset, post, info_positions, bundle, split['held_out'])
            if max(equivalence.values()) >= 0.001:
                raise ValueError('offline baseline equivalence failed')
            baseline_text, baseline_raw, baseline_diag = evaluate_scores(
                dataset, post, info_positions, export, split['held_out'],
                np.asarray(export['scores_f_inference'], dtype=np.float32))
            baseline_recomputed = extract_detection_row(baseline_raw)
            for key in ('3d_easy', '3d_moderate', '3d_hard'):
                if abs(baseline_recomputed[key] - baseline[key]) >= 1e-6:
                    raise ValueError('custom score baseline AP mismatch for %s' % key)
            prefix = '%d_%s' % (split_seed, seed_name)
            (output_dir / (prefix + '_baseline.txt')).write_text(
                baseline_text, encoding='utf-8')
            for policy in POLICIES:
                result_text, raw_result, intervention_diag = evaluate_scores(
                    dataset, post, info_positions, export, split['held_out'],
                    policy_scores[policy])
                metric = extract_detection_row(raw_result)
                diagnostics = score_diagnostics(
                    export, split['held_out'], heldout_route,
                    residuals[policy], export['scores_f_inference'],
                    policy_scores[policy], baseline_diag, intervention_diag)
                rows.append({
                    'split_seed': split_seed, 'split_sha256': split['sha256'],
                    'seed_name': seed_name, 'detector_seed': bundle['seed'],
                    'policy': policy, 'alpha': chosen[policy],
                    'baseline_3d_easy': baseline['3d_easy'],
                    'baseline_3d_moderate': baseline['3d_moderate'],
                    'baseline_3d_hard': baseline['3d_hard'],
                    'intervention_3d_easy': metric['3d_easy'],
                    'intervention_3d_moderate': metric['3d_moderate'],
                    'intervention_3d_hard': metric['3d_hard'],
                    'delta_3d_easy': metric['3d_easy'] - baseline['3d_easy'],
                    'delta_3d_moderate': metric['3d_moderate'] - baseline['3d_moderate'],
                    'delta_3d_hard': metric['3d_hard'] - baseline['3d_hard'],
                    **diagnostics,
                })
                (output_dir / (prefix + '_' + policy + '.txt')).write_text(
                    result_text, encoding='utf-8')

    aggregates = aggregate(rows)
    gate = decide_gate(rows, aggregates)
    summary = {
        'status': 'complete', 'experiment': 'VP-GP-P2A',
        'scope': 'five-split real KITTI AP; score-only re-ranking; original WBF',
        'split_seeds': list(DEFAULT_SPLIT_SEEDS),
        'reference_split_sha256': reference_hash,
        'training_frames': 'explore_train only',
        'calibration_frames': 'P20 support and alpha selection only',
        'heldout_frames': 'final AP only',
        'eligibility': 'distance >= 30m AND vp_count < distance P20 AND lidar_count < distance P20',
        'alphas': list(ALPHAS),
        'alpha_selection': 'maximum calibration deployment-prevalence proposal AUPRC; smaller-alpha tie break',
        'score_formula': 'logit(score_new) = logit(fusion_score) + alpha * (model_logit - M0_logit)',
        'box_policy': 'boxes_f copied unchanged; score only',
        'aggregate': aggregates, 'gate': gate, 'rows': rows,
    }
    write_csv(output_dir / 'per_split_metrics.csv', rows)
    write_csv(output_dir / 'aggregate.csv', aggregates)
    write_csv(output_dir / 'alpha_calibration.csv', alpha_rows)
    write_csv(output_dir / 'support_thresholds.csv', threshold_rows)
    write_csv(output_dir / 'model_training.csv', model_rows)
    write_csv(output_dir / 'model_coefficients.csv', coefficient_rows)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, output_dir / 'report.md')
    print(json.dumps({'status': 'complete', 'experiment': 'VP-GP-P2A',
                      'gate': gate}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
