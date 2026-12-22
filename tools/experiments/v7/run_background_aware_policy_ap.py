"""Evaluate frozen background-aware P/F-XY routing with real KITTI AP.

Models are fit on source explore_train frames.  Routing thresholds are fixed
from source calibration proposal rates and then applied unchanged to the other
seed's held-out frames.  The complete predefined policy/rate grid is reported;
held-out AP is not used for policy selection.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .diagnose_background_aware_routing import score_maps
from .diagnose_eligible_geometry_policy import route_diagnostics
from .run_frozen_geometry_policy import (
    evaluate_baseline, load_seed_bundle, read_json, threshold_for_rate)


DEFAULT_POLICIES = (
    'objectness_only',
    'direct_scores_box',
    'product_m1_counts',
    'product_m2_nonroad_geometry',
    'product_m3_plus_road_support',
    'product_m4_plus_road_height',
)


def gain_diagnostics(export, route, gain_threshold):
    gain = export['gain']
    finite = np.isfinite(gain)
    safe_gain = np.where(finite, gain, 0.0)
    matched = export['matched'] & finite
    positive = route & matched & (safe_gain > gain_threshold)
    negative = route & matched & (safe_gain < -gain_threshold)
    positive_sum = float(gain[positive].sum())
    negative_sum = float(gain[negative].sum())
    return {
        'selected_positive_gain_sum': positive_sum,
        'selected_negative_gain_sum': negative_sum,
        'selected_net_gain_sum': positive_sum + negative_sum,
    }


def build_routes(source, target, split, rates, policies, gain_threshold,
                 max_negative_ratio):
    maps, source_valid, target_valid = score_maps(
        source, target, split, gain_threshold, max_negative_ratio)
    missing = sorted(set(policies) - set(maps))
    if missing:
        raise ValueError('unknown policies: %s' % ', '.join(missing))
    routes = []
    for policy_name in policies:
        source_scores, target_scores = maps[policy_name]
        for rate in rates:
            threshold = threshold_for_rate(source_scores, source_valid, rate)
            source_safe = np.where(
                np.isfinite(source_scores), source_scores, -np.inf)
            target_safe = np.where(
                np.isfinite(target_scores), target_scores, -np.inf)
            routes.append({
                'policy': policy_name,
                'requested_source_rate': rate,
                'threshold': threshold,
                'source_route': source_valid & (source_safe >= threshold),
                'target_route': target_valid & (target_safe >= threshold),
            })
    return routes


def evaluate_grid(dataset, post, positions, bundle, frames, routes,
                  route_key, baseline, gain_threshold):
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
            **route_diagnostics(
                bundle['export'], frames, bundle['export']['valid'], route,
                gain_threshold),
            **gain_diagnostics(bundle['export'], route, gain_threshold),
            'result_text': text,
        })
    return results


def csv_rows(summary):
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
        '# V7-P3 background-aware frozen routing AP', '',
        '| Train | Test | Policy | Source rate | Held-out route | Matched route | Harm recall | Beneficial damage | Net gain | Delta AP Mod |',
        '|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for direction in summary['directions']:
        for result in direction['heldout']['policies']:
            lines.append(
                '| {train} | {test} | {policy} | {requested:.0%} | '
                '{route:.2%} | {matched:.2%} | {harm:.2%} | {damage:.2%} | '
                '{net:+.4f} | {delta:+.4f} |'.format(
                    train=direction['train_seed'],
                    test=direction['test_seed'],
                    policy=result['policy'],
                    requested=result['requested_source_rate'],
                    route=result['route_rate_all_valid'],
                    matched=result['matched_fraction_in_route'],
                    harm=result['harmed_recovery_rate'],
                    damage=result['beneficial_damage_rate'],
                    net=result['selected_net_gain_sum'],
                    delta=result['delta_3d_moderate']))
    lines.extend([
        '',
        'All thresholds come from source calibration proposal rates.',
        'Held-out results are reported for the complete predefined grid.',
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
    parser.add_argument('--gain_threshold', type=float, default=0.01)
    parser.add_argument('--routing_rates', type=float, nargs='+',
                        default=[0.01, 0.03])
    parser.add_argument('--policies', nargs='+', default=list(DEFAULT_POLICIES))
    parser.add_argument('--max_negative_ratio', type=float, default=20.0)
    args = parser.parse_args()
    if len(args.seed_bundle) != 2:
        raise ValueError('exactly two seed bundles are required')
    if any(rate <= 0 or rate >= 1 for rate in args.routing_rates):
        raise ValueError('routing rates must be between zero and one')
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
        'scope': 'background_aware_frozen_policy_real_kitti_ap',
        'gain_threshold': args.gain_threshold,
        'routing_rates': sorted(set(args.routing_rates)),
        'policies': args.policies,
        'split_sha256': split['sha256'],
        'directions': [],
    }
    for source_name, target_name in ((names[0], names[1]), (names[1], names[0])):
        source, target = bundles[source_name], bundles[target_name]
        routes = build_routes(
            source, target, split, summary['routing_rates'], args.policies,
            args.gain_threshold, args.max_negative_ratio)
        calibration_baseline, calibration_equivalence = evaluate_baseline(
            dataset, post, positions, source, split['calibration'])
        heldout_baseline, heldout_equivalence = evaluate_baseline(
            dataset, post, positions, target, split['held_out'])
        calibration = evaluate_grid(
            dataset, post, positions, source, split['calibration'], routes,
            'source_route', calibration_baseline, args.gain_threshold)
        heldout = evaluate_grid(
            dataset, post, positions, target, split['held_out'], routes,
            'target_route', heldout_baseline, args.gain_threshold)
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

    rows = csv_rows(summary)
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
