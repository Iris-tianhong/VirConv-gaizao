"""Five-frame-split robustness test for D4 AP-critical weighting.

Only two pre-registered policies are compared at a fixed 3% source-
calibration routing rate: ordinary D4 gain supervision and D4 with 5x
rescue/damage weighting.  Road features and held-out tuning are excluded.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .diagnose_eligible_geometry_policy import route_diagnostics
from .run_ap_critical_weighted_policy import (
    build_score_maps, critical_diagnostics)
from .run_background_aware_policy_ap import gain_diagnostics
from .run_frozen_geometry_policy import (
    evaluate_baseline, load_seed_bundle, read_json, threshold_for_rate)


SPLIT_COUNTS = (2261, 754, 754)
DEFAULT_SPLIT_SEEDS = (20260829, 20260830, 20260831, 20260901, 20260902)
POLICIES = ('d4_gain_unweighted', 'd4_gain_critical_weighted')


def make_frame_split(frame_ids, split_seed):
    ordered = sorted(str(value) for value in frame_ids)
    if len(ordered) != 3769 or len(set(ordered)) != 3769:
        raise ValueError('multi-split test requires 3769 unique frame IDs')
    permutation = np.random.RandomState(split_seed).permutation(len(ordered))
    shuffled = [ordered[index] for index in permutation]
    n_train, n_calibration, n_held = SPLIT_COUNTS
    split = {
        'split_seed': int(split_seed),
        'explore_train': shuffled[:n_train],
        'calibration': shuffled[n_train:n_train + n_calibration],
        'held_out': shuffled[n_train + n_calibration:n_train + n_calibration + n_held],
    }
    canonical = json.dumps(
        split, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    split['sha256'] = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    return split


def validate_frame_universe(bundles):
    universes = []
    for bundle in bundles.values():
        frames = bundle['export']['frame_id'].astype(str).tolist()
        if len(frames) != 3769 or len(set(frames)) != 3769:
            raise ValueError('proposal export must contain 3769 unique frames')
        universes.append(set(frames))
    if universes[0] != universes[1]:
        raise ValueError('seed exports have different frame universes')
    return sorted(universes[0])


def reproduce_reference_split(frame_ids, reference_path, split_seeds):
    reference = read_json(reference_path)
    if int(reference['split_seed']) not in split_seeds:
        raise ValueError('reference split seed must be included in split_seeds')
    reproduced = make_frame_split(frame_ids, int(reference['split_seed']))
    if reproduced != reference:
        raise ValueError('multi-split generator does not reproduce reference split')
    return reference['sha256']


def frozen_routes(source, target, split, routing_rate, iou_threshold,
                  gain_threshold, rescue_weight, damage_weight,
                  max_negative_ratio):
    maps, source_valid, target_valid = build_score_maps(
        source, target, split, iou_threshold, gain_threshold,
        rescue_weight, damage_weight, max_negative_ratio)
    routes = {}
    for policy in POLICIES:
        source_scores, target_scores = maps[policy]
        threshold = threshold_for_rate(
            source_scores, source_valid, routing_rate)
        safe_target = np.where(
            np.isfinite(target_scores), target_scores, -np.inf)
        routes[policy] = {
            'threshold': threshold,
            'route': target_valid & (safe_target >= threshold),
        }
    return routes


def evaluate_policy(dataset, post, positions, bundle, frames, route,
                    baseline, iou_threshold, gain_threshold):
    from tools.experiments.v6.v6_quick_oracle import extract_detection_row
    from tools.experiments.v6.v6_xy_route_eval import evaluate_route

    text, raw_result, _ = evaluate_route(
        dataset, post, positions, bundle['export'], frames, route)
    metric = extract_detection_row(raw_result)
    diagnostics = route_diagnostics(
        bundle['export'], frames, bundle['export']['valid'], route,
        gain_threshold)
    critical = critical_diagnostics(
        bundle['export'], frames, route, iou_threshold, gain_threshold)
    efficiency = (critical['rescue_recall'] / critical['damage_rate']
                  if critical['damage_rate'] else None)
    return {
        **metric,
        'delta_3d_moderate': metric['3d_moderate'] - baseline['3d_moderate'],
        'delta_3d_hard': metric['3d_hard'] - baseline['3d_hard'],
        **diagnostics,
        **gain_diagnostics(bundle['export'], route, gain_threshold),
        **critical,
        'rescue_efficiency': efficiency,
        'result_text': text,
    }


def aggregate(rows):
    groups = {}
    for row in rows:
        key = (row['train_seed'], row['test_seed'], row['policy'])
        groups.setdefault(key, []).append(row)
    result = []
    for (train_seed, test_seed, policy), items in sorted(groups.items()):
        moderate = np.asarray([item['delta_3d_moderate'] for item in items])
        hard = np.asarray([item['delta_3d_hard'] for item in items])
        result.append({
            'train_seed': train_seed,
            'test_seed': test_seed,
            'policy': policy,
            'split_count': len(items),
            'moderate_mean': float(moderate.mean()),
            'moderate_std': float(moderate.std(ddof=1)),
            'moderate_positive_splits': int((moderate > 0).sum()),
            'hard_mean': float(hard.mean()),
            'hard_std': float(hard.std(ddof=1)),
            'hard_positive_splits': int((hard > 0).sum()),
            'rescue_recall_mean': float(np.mean([
                item['rescue_recall'] for item in items])),
            'damage_rate_mean': float(np.mean([
                item['damage_rate'] for item in items])),
        })
    return result


def paired_advantage(rows):
    indexed = {
        (row['split_seed'], row['train_seed'], row['test_seed'], row['policy']): row
        for row in rows
    }
    pairs = []
    identities = sorted(set(
        (row['split_seed'], row['train_seed'], row['test_seed']) for row in rows))
    for split_seed, train_seed, test_seed in identities:
        base = indexed[(split_seed, train_seed, test_seed, POLICIES[0])]
        weighted = indexed[(split_seed, train_seed, test_seed, POLICIES[1])]
        pairs.append({
            'split_seed': split_seed,
            'train_seed': train_seed,
            'test_seed': test_seed,
            'moderate_advantage': (
                weighted['delta_3d_moderate'] - base['delta_3d_moderate']),
            'hard_advantage': (
                weighted['delta_3d_hard'] - base['delta_3d_hard']),
            'rescue_recall_advantage': (
                weighted['rescue_recall'] - base['rescue_recall']),
            'damage_rate_advantage': (
                weighted['damage_rate'] - base['damage_rate']),
        })
    moderate = np.asarray([item['moderate_advantage'] for item in pairs])
    hard = np.asarray([item['hard_advantage'] for item in pairs])
    summary = {
        'comparison_count': len(pairs),
        'moderate_advantage_mean': float(moderate.mean()),
        'moderate_advantage_std': float(moderate.std(ddof=1)),
        'moderate_weighted_better_count': int((moderate > 0).sum()),
        'hard_advantage_mean': float(hard.mean()),
        'hard_advantage_std': float(hard.std(ddof=1)),
        'hard_weighted_better_count': int((hard > 0).sum()),
    }
    return pairs, summary


def write_report(summary, path):
    lines = [
        '# V7-P6 five-split D4 robustness', '',
        'Fixed routing rate: {:.0%}'.format(summary['routing_rate']), '',
        '| Train | Test | Policy | Mean Mod | Std Mod | Positive Mod | Mean Hard | Std Hard | Positive Hard |',
        '|---:|---:|---|---:|---:|---:|---:|---:|---:|',
    ]
    for item in summary['aggregate']:
        lines.append(
            '| {train} | {test} | {policy} | {mod:+.4f} | {mod_std:.4f} | '
            '{mod_pos}/{count} | {hard:+.4f} | {hard_std:.4f} | '
            '{hard_pos}/{count} |'.format(
                train=item['train_seed'], test=item['test_seed'],
                policy=item['policy'], mod=item['moderate_mean'],
                mod_std=item['moderate_std'],
                mod_pos=item['moderate_positive_splits'],
                count=item['split_count'], hard=item['hard_mean'],
                hard_std=item['hard_std'],
                hard_pos=item['hard_positive_splits']))
    paired = summary['paired_advantage_summary']
    lines.extend([
        '',
        'Weighted-minus-unweighted Moderate advantage: '
        '{:+.4f} +/- {:.4f}; weighted better in {}/{} comparisons.'.format(
            paired['moderate_advantage_mean'],
            paired['moderate_advantage_std'],
            paired['moderate_weighted_better_count'],
            paired['comparison_count']),
        'Weighted-minus-unweighted Hard advantage: '
        '{:+.4f} +/- {:.4f}; weighted better in {}/{} comparisons.'.format(
            paired['hard_advantage_mean'], paired['hard_advantage_std'],
            paired['hard_weighted_better_count'], paired['comparison_count']),
        '',
        'All split seeds, weights, and the 3% routing rate are pre-registered.',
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
    parser.add_argument('--reference_split', type=Path, required=True)
    parser.add_argument('--cfg_file', default='tools/cfgs/models/kitti/VirConv-T.yaml')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--split_seeds', type=int, nargs='+',
                        default=list(DEFAULT_SPLIT_SEEDS))
    parser.add_argument('--routing_rate', type=float, default=0.03)
    parser.add_argument('--iou_threshold', type=float, default=0.7)
    parser.add_argument('--gain_threshold', type=float, default=0.01)
    parser.add_argument('--rescue_weight', type=float, default=5.0)
    parser.add_argument('--damage_weight', type=float, default=5.0)
    parser.add_argument('--max_negative_ratio', type=float, default=20.0)
    args = parser.parse_args()
    if len(args.seed_bundle) != 2:
        raise ValueError('exactly two seed bundles are required')
    if len(args.split_seeds) != 5 or len(set(args.split_seeds)) != 5:
        raise ValueError('exactly five unique split seeds are required')
    if not 0 < args.routing_rate < 1:
        raise ValueError('routing_rate must be between zero and one')
    bundles = {
        name: load_seed_bundle(export_dir, geometry_dir)
        for name, export_dir, geometry_dir in args.seed_bundle
    }
    if len(bundles) != 2:
        raise ValueError('seed bundle names must be unique')
    frame_ids = validate_frame_universe(bundles)
    reference_hash = reproduce_reference_split(
        frame_ids, args.reference_split, set(args.split_seeds))

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    from pcdet.utils import common_utils
    logger = common_utils.create_logger(output_dir / 'run.log', rank=0)
    from tools.experiments.v6.v6_xy_route_eval import build_eval_context
    dataset, post, positions = build_eval_context(args.cfg_file, logger)

    names = list(bundles)
    rows = []
    for split_seed in args.split_seeds:
        split = make_frame_split(frame_ids, split_seed)
        for source_name, target_name in (
                (names[0], names[1]), (names[1], names[0])):
            source, target = bundles[source_name], bundles[target_name]
            routes = frozen_routes(
                source, target, split, args.routing_rate,
                args.iou_threshold, args.gain_threshold,
                args.rescue_weight, args.damage_weight,
                args.max_negative_ratio)
            baseline, equivalence = evaluate_baseline(
                dataset, post, positions, target, split['held_out'])
            if max(equivalence.values()) >= 0.001:
                raise ValueError('offline baseline equivalence failed')
            for policy in POLICIES:
                result = evaluate_policy(
                    dataset, post, positions, target, split['held_out'],
                    routes[policy]['route'], baseline,
                    args.iou_threshold, args.gain_threshold)
                row = {
                    'split_seed': split_seed,
                    'split_sha256': split['sha256'],
                    'train_seed': source['seed'],
                    'test_seed': target['seed'],
                    'policy': policy,
                    'threshold': routes[policy]['threshold'],
                    **result,
                }
                filename = '{}_{}_to_{}_{}.txt'.format(
                    split_seed, source_name, target_name, policy)
                (output_dir / filename).write_text(
                    row.pop('result_text'), encoding='utf-8')
                rows.append(row)

    aggregates = aggregate(rows)
    paired_rows, paired_summary = paired_advantage(rows)
    summary = {
        'status': 'complete',
        'scope': 'five_frame_split_d4_weighting_robustness_real_kitti_ap',
        'split_seeds': args.split_seeds,
        'reference_split_sha256': reference_hash,
        'routing_rate': args.routing_rate,
        'iou_threshold': args.iou_threshold,
        'gain_threshold': args.gain_threshold,
        'rescue_weight': args.rescue_weight,
        'damage_weight': args.damage_weight,
        'policies': list(POLICIES),
        'aggregate': aggregates,
        'paired_advantage': paired_rows,
        'paired_advantage_summary': paired_summary,
        'rows': rows,
    }
    with (output_dir / 'per_split_metrics.csv').open(
            'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / 'aggregate.csv').open(
            'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregates[0]))
        writer.writeheader()
        writer.writerows(aggregates)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, output_dir / 'report.md')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
