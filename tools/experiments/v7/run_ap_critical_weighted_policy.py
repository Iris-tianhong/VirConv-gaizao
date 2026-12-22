"""Frozen AP test for AP-critical sample weighting around the D4 policy.

The predefined comparison is:
1) D4 scores+initial-box with ordinary gain-harm supervision;
2) the same D4 model with rescue/damage samples upweighted;
3) D4+road-support with the identical AP-critical weighting.

Models train on source explore_train frames.  Thresholds are fixed from source
calibration proposal rates and applied unchanged to the other seed's held-out
frames.  Held-out AP is never used to select a policy or rate.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .diagnose_eligible_geometry_policy import route_diagnostics
from .probe_ap_critical_ablation import crossing_masks, feature_sets, task_labels
from .probe_objectness_routing_feasibility import deterministic_negative_sample
from .run_background_aware_policy_ap import gain_diagnostics
from .run_frozen_geometry_policy import (
    evaluate_baseline, fit_preprocessor, load_seed_bundle, read_json,
    threshold_for_rate, transform)


POLICIES = (
    'd4_gain_unweighted',
    'd4_gain_critical_weighted',
    'd7_road_critical_weighted',
)


def critical_sample_weights(export, frame_ids, selected_mask, iou_threshold,
                            gain_threshold, rescue_weight, damage_weight):
    masks = crossing_masks(
        export, frame_ids, iou_threshold, gain_threshold)
    weights = np.ones(export['valid'].shape, dtype=np.float64)
    weights[masks['rescue']] = rescue_weight
    weights[masks['damage']] = damage_weight
    return weights[selected_mask]


def fit_probability(train_x, train_y, train_weight, matrices,
                    sampled_indices, seed):
    from sklearn.linear_model import LogisticRegression

    sampled_x = train_x[sampled_indices]
    sampled_y = train_y[sampled_indices]
    sampled_weight = train_weight[sampled_indices]
    median, mean, scale = fit_preprocessor(sampled_x)
    model = LogisticRegression(
        C=1.0, class_weight='balanced', solver='liblinear',
        max_iter=2000, random_state=seed)
    model.fit(
        transform(sampled_x, median, mean, scale), sampled_y,
        sample_weight=sampled_weight)
    return [
        model.predict_proba(transform(matrix, median, mean, scale))[:, 1]
        for matrix in matrices
    ]


def valid_mask(export, frame_ids):
    return (np.isin(export['frame_id'].astype(str),
                    np.asarray(frame_ids).astype(str))[:, None]
            & export['valid'])


def expand(values, mask, shape):
    result = np.full(shape, np.nan, dtype=np.float64)
    result[mask] = values
    return result


def build_score_maps(source, target, split, iou_threshold, gain_threshold,
                     rescue_weight, damage_weight, max_negative_ratio):
    source_features = feature_sets(source)
    target_features = feature_sets(target)
    train_mask, train_y, _ = task_labels(
        source['export'], split['explore_train'], 'gain_harmed_vs_all',
        iou_threshold, gain_threshold)
    train_weights = critical_sample_weights(
        source['export'], split['explore_train'], train_mask,
        iou_threshold, gain_threshold, rescue_weight, damage_weight)
    unweighted = np.ones_like(train_weights)
    sampled = deterministic_negative_sample(
        train_y, max_negative_ratio, 20260919)
    source_calibration = valid_mask(source['export'], split['calibration'])
    target_heldout = valid_mask(target['export'], split['held_out'])

    matrix_specs = {
        'd4_gain_unweighted': ('d4_scores_box', unweighted),
        'd4_gain_critical_weighted': ('d4_scores_box', train_weights),
        'd7_road_critical_weighted': (
            'd7_box_plus_road_support', train_weights),
    }
    maps = {}
    for policy_index, (policy, (feature_name, weights)) in enumerate(
            matrix_specs.items()):
        source_scores, target_scores = fit_probability(
            source_features[feature_name][train_mask], train_y, weights,
            [source_features[feature_name][source_calibration],
             target_features[feature_name][target_heldout]],
            sampled, 20260919 + policy_index)
        maps[policy] = (
            expand(source_scores, source_calibration,
                   source['export']['valid'].shape),
            expand(target_scores, target_heldout,
                   target['export']['valid'].shape),
        )
    return maps, source_calibration, target_heldout


def build_routes(source, target, split, rates, iou_threshold, gain_threshold,
                 rescue_weight, damage_weight, max_negative_ratio):
    maps, source_valid, target_valid = build_score_maps(
        source, target, split, iou_threshold, gain_threshold,
        rescue_weight, damage_weight, max_negative_ratio)
    routes = []
    for policy in POLICIES:
        source_scores, target_scores = maps[policy]
        for rate in rates:
            threshold = threshold_for_rate(source_scores, source_valid, rate)
            source_safe = np.where(
                np.isfinite(source_scores), source_scores, -np.inf)
            target_safe = np.where(
                np.isfinite(target_scores), target_scores, -np.inf)
            routes.append({
                'policy': policy,
                'requested_source_rate': rate,
                'threshold': threshold,
                'source_route': source_valid & (source_safe >= threshold),
                'target_route': target_valid & (target_safe >= threshold),
            })
    return routes


def critical_diagnostics(export, frame_ids, route, iou_threshold,
                         gain_threshold):
    masks = crossing_masks(
        export, frame_ids, iou_threshold, gain_threshold)

    def routed(name):
        return int((route & masks[name]).sum())

    def rate(name):
        count = int(masks[name].sum())
        return float(routed(name) / count) if count else None

    return {
        'rescue_count': int(masks['rescue'].sum()),
        'rescue_routed_count': routed('rescue'),
        'rescue_recall': rate('rescue'),
        'damage_count': int(masks['damage'].sum()),
        'damage_routed_count': routed('damage'),
        'damage_rate': rate('damage'),
        'safe_routed_count': routed('safe'),
        'irrelevant_routed_count': routed('irrelevant'),
    }


def evaluate_grid(dataset, post, positions, bundle, frames, routes, route_key,
                  baseline, iou_threshold, gain_threshold):
    from tools.experiments.v6.v6_quick_oracle import extract_detection_row
    from tools.experiments.v6.v6_xy_route_eval import evaluate_route

    results = []
    for item in routes:
        route = item[route_key]
        text, raw_result, _ = evaluate_route(
            dataset, post, positions, bundle['export'], frames, route)
        metric = extract_detection_row(raw_result)
        results.append({
            'policy': item['policy'],
            'requested_source_rate': item['requested_source_rate'],
            'threshold': item['threshold'],
            **metric,
            'delta_3d_moderate': (
                metric['3d_moderate'] - baseline['3d_moderate']),
            'delta_3d_hard': metric['3d_hard'] - baseline['3d_hard'],
            **route_diagnostics(
                bundle['export'], frames, bundle['export']['valid'], route,
                gain_threshold),
            **gain_diagnostics(bundle['export'], route, gain_threshold),
            **critical_diagnostics(
                bundle['export'], frames, route, iou_threshold,
                gain_threshold),
            'result_text': text,
        })
    return results


def flatten(summary):
    rows = []
    for direction in summary['directions']:
        common = {
            'train_seed': direction['train_seed'],
            'test_seed': direction['test_seed'],
        }
        for split_name in ('calibration', 'heldout'):
            for result in direction[split_name]['policies']:
                rows.append({
                    **common,
                    'evaluation_split': split_name,
                    **result,
                })
    return rows


def write_report(summary, path):
    lines = [
        '# V7-P5 AP-critical weighted policy AP', '',
        '| Train | Test | Policy | Rate | Route | Rescue recall | Damage rate | Delta Mod | Delta Hard |',
        '|---:|---:|---|---:|---:|---:|---:|---:|---:|',
    ]
    for direction in summary['directions']:
        for result in direction['heldout']['policies']:
            lines.append(
                '| {train} | {test} | {policy} | {rate:.0%} | {route:.2%} | '
                '{rescue:.2%} | {damage:.2%} | {mod:+.4f} | {hard:+.4f} |'.format(
                    train=direction['train_seed'], test=direction['test_seed'],
                    policy=result['policy'],
                    rate=result['requested_source_rate'],
                    route=result['route_rate_all_valid'],
                    rescue=result['rescue_recall'],
                    damage=result['damage_rate'],
                    mod=result['delta_3d_moderate'],
                    hard=result['delta_3d_hard']))
    lines.extend([
        '',
        'Weights and routing rates are pre-registered; no held-out selection is performed.',
        'XY replacement is followed by the original VirConv WBF post-processing.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_seed_bundle(value):
    parts = value.split('=', 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            'seed bundle must be NAME=PROPOSAL_EXPORT_DIR=GEOMETRY_DIR')
    return parts[0], Path(parts[1]), Path(parts[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed_bundle', action='append', type=parse_seed_bundle,
                        required=True)
    parser.add_argument('--split_file', type=Path, required=True)
    parser.add_argument('--cfg_file', default='tools/cfgs/models/kitti/VirConv-T.yaml')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--iou_threshold', type=float, default=0.7)
    parser.add_argument('--gain_threshold', type=float, default=0.01)
    parser.add_argument('--routing_rates', type=float, nargs='+',
                        default=[0.01, 0.03])
    parser.add_argument('--rescue_weight', type=float, default=5.0)
    parser.add_argument('--damage_weight', type=float, default=5.0)
    parser.add_argument('--max_negative_ratio', type=float, default=20.0)
    args = parser.parse_args()
    if len(args.seed_bundle) != 2:
        raise ValueError('exactly two seed bundles are required')
    if any(rate <= 0 or rate >= 1 for rate in args.routing_rates):
        raise ValueError('routing rates must be between zero and one')
    if args.rescue_weight <= 0 or args.damage_weight <= 0:
        raise ValueError('sample weights must be positive')
    bundles = {
        name: load_seed_bundle(export_dir, geometry_dir)
        for name, export_dir, geometry_dir in args.seed_bundle
    }
    if len(bundles) != 2:
        raise ValueError('seed bundle names must be unique')
    split = read_json(args.split_file)
    for bundle in bundles.values():
        if str(bundle['export']['split_sha256']) != split['sha256']:
            raise ValueError('proposal export/split mismatch')

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    from pcdet.utils import common_utils
    logger = common_utils.create_logger(output_dir / 'run.log', rank=0)
    from tools.experiments.v6.v6_xy_route_eval import build_eval_context
    dataset, post, positions = build_eval_context(args.cfg_file, logger)

    names = list(bundles)
    summary = {
        'status': 'complete',
        'scope': 'ap_critical_weighted_frozen_policy_real_kitti_ap',
        'iou_threshold': args.iou_threshold,
        'gain_threshold': args.gain_threshold,
        'routing_rates': sorted(set(args.routing_rates)),
        'rescue_weight': args.rescue_weight,
        'damage_weight': args.damage_weight,
        'policies': list(POLICIES),
        'split_sha256': split['sha256'],
        'directions': [],
    }
    for source_name, target_name in ((names[0], names[1]), (names[1], names[0])):
        source, target = bundles[source_name], bundles[target_name]
        routes = build_routes(
            source, target, split, summary['routing_rates'],
            args.iou_threshold, args.gain_threshold, args.rescue_weight,
            args.damage_weight, args.max_negative_ratio)
        calibration_baseline, calibration_equivalence = evaluate_baseline(
            dataset, post, positions, source, split['calibration'])
        heldout_baseline, heldout_equivalence = evaluate_baseline(
            dataset, post, positions, target, split['held_out'])
        calibration = evaluate_grid(
            dataset, post, positions, source, split['calibration'], routes,
            'source_route', calibration_baseline, args.iou_threshold,
            args.gain_threshold)
        heldout = evaluate_grid(
            dataset, post, positions, target, split['held_out'], routes,
            'target_route', heldout_baseline, args.iou_threshold,
            args.gain_threshold)
        direction = {
            'train_name': source_name,
            'train_seed': source['seed'],
            'test_name': target_name,
            'test_seed': target['seed'],
            'calibration': {
                'baseline': calibration_baseline,
                'offline_equivalence_abs': calibration_equivalence,
                'policies': calibration,
            },
            'heldout': {
                'baseline': heldout_baseline,
                'offline_equivalence_abs': heldout_equivalence,
                'policies': heldout,
            },
        }
        summary['directions'].append(direction)
        for split_name in ('calibration', 'heldout'):
            for result in direction[split_name]['policies']:
                filename = '{}_to_{}_{}_{}pct_{}.txt'.format(
                    source_name, target_name, result['policy'],
                    int(100 * result['requested_source_rate']), split_name)
                (output_dir / filename).write_text(
                    result.pop('result_text'), encoding='utf-8')

    rows = flatten(summary)
    with (output_dir / 'metrics.csv').open(
            'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, output_dir / 'report.md')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
