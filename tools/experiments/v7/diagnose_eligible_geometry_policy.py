"""Diagnose a label-blind Top-K eligibility layer before V7-P2b AP tests.

The eligibility decision uses only an inference-time score.  GT matching and
XY gain are used after routing solely to measure whether the candidate set and
the frozen geometry-risk ranking reach the intended objects.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .run_frozen_geometry_policy import (
    fit_models, load_seed_bundle, probability, read_json, threshold_for_rate)


SCORE_FIELDS = {
    'fusion': 'scores_f_inference',
    'initial': 'proposal_scores',
}


def frame_subset_mask(export, frame_ids):
    frames = np.asarray(frame_ids).astype(str)
    return np.isin(export['frame_id'].astype(str), frames)[:, None]


def topk_eligibility(export, frame_ids, score_field, top_k):
    """Return per-frame Top-K eligibility without consulting GT fields."""
    if score_field not in SCORE_FIELDS.values():
        raise ValueError('unsupported eligibility score field: %s' % score_field)
    if top_k <= 0:
        raise ValueError('top_k must be positive')
    subset = frame_subset_mask(export, frame_ids)
    valid = subset & export['valid'] & np.isfinite(export[score_field])
    eligible = np.zeros_like(valid, dtype=bool)
    scores = export[score_field]
    for frame_index in np.flatnonzero(subset[:, 0]):
        indices = np.flatnonzero(valid[frame_index])
        if not len(indices):
            continue
        order = np.argsort(-scores[frame_index, indices], kind='mergesort')
        eligible[frame_index, indices[order[:top_k]]] = True
    return eligible


def safe_rate(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def group_masks(export, frame_ids, gain_threshold):
    subset = frame_subset_mask(export, frame_ids)
    valid = subset & export['valid']
    matched = valid & export['matched']
    finite_gain = np.isfinite(export['gain'])
    safe_gain = np.where(finite_gain, export['gain'], 0.0)
    return {
        'valid': valid,
        'unmatched': valid & ~export['matched'],
        'matched_harmed': (matched & finite_gain
                           & (safe_gain > gain_threshold)),
        'matched_beneficial': (matched & finite_gain
                               & (safe_gain < -gain_threshold)),
        'matched_neutral': (matched & finite_gain
                            & (np.abs(safe_gain) <= gain_threshold)),
    }


def eligibility_diagnostics(export, frame_ids, eligible, gain_threshold):
    groups = group_masks(export, frame_ids, gain_threshold)
    eligible_count = int((eligible & groups['valid']).sum())
    matched_eligible = eligible & export['matched'] & groups['valid']
    unmatched_eligible = eligible & groups['unmatched']
    harmed_eligible = eligible & groups['matched_harmed']
    beneficial_eligible = eligible & groups['matched_beneficial']
    return {
        'valid_count': int(groups['valid'].sum()),
        'eligible_count': eligible_count,
        'eligible_rate': safe_rate(eligible_count, int(groups['valid'].sum())),
        'matched_eligible_count': int(matched_eligible.sum()),
        'matched_fraction_in_eligible': safe_rate(
            int(matched_eligible.sum()), eligible_count),
        'unmatched_eligible_count': int(unmatched_eligible.sum()),
        'unmatched_fraction_in_eligible': safe_rate(
            int(unmatched_eligible.sum()), eligible_count),
        'harmed_count': int(groups['matched_harmed'].sum()),
        'harmed_eligible_count': int(harmed_eligible.sum()),
        'harmed_eligibility_recall': safe_rate(
            int(harmed_eligible.sum()), int(groups['matched_harmed'].sum())),
        'beneficial_count': int(groups['matched_beneficial'].sum()),
        'beneficial_eligible_count': int(beneficial_eligible.sum()),
        'beneficial_eligibility_recall': safe_rate(
            int(beneficial_eligible.sum()), int(groups['matched_beneficial'].sum())),
    }


def distribution_stats(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {'count': 0, 'mean': None, 'p50': None, 'p90': None,
                'p95': None, 'p99': None}
    return {
        'count': int(len(values)),
        'mean': float(values.mean()),
        'p50': float(np.percentile(values, 50)),
        'p90': float(np.percentile(values, 90)),
        'p95': float(np.percentile(values, 95)),
        'p99': float(np.percentile(values, 99)),
    }


def risk_distributions(export, frame_ids, risk_scores, gain_threshold,
                       eligible=None):
    groups = group_masks(export, frame_ids, gain_threshold)
    if eligible is not None:
        groups = {name: mask & eligible for name, mask in groups.items()}
    return {
        name: distribution_stats(risk_scores[mask])
        for name, mask in groups.items() if name != 'valid'
    }


def route_diagnostics(export, frame_ids, eligible, route, gain_threshold):
    groups = group_masks(export, frame_ids, gain_threshold)
    valid_route = route & groups['valid']
    eligible_count = int((eligible & groups['valid']).sum())
    routed_count = int(valid_route.sum())
    routed_matched = int((valid_route & export['matched']).sum())
    routed_unmatched = int((valid_route & groups['unmatched']).sum())
    harmed_routed = int((valid_route & groups['matched_harmed']).sum())
    beneficial_routed = int((valid_route & groups['matched_beneficial']).sum())
    return {
        'eligible_count': eligible_count,
        'routed_count': routed_count,
        'route_rate_all_valid': safe_rate(routed_count, int(groups['valid'].sum())),
        'route_rate_within_eligible': safe_rate(routed_count, eligible_count),
        'routed_matched_count': routed_matched,
        'matched_fraction_in_route': safe_rate(routed_matched, routed_count),
        'routed_unmatched_count': routed_unmatched,
        'unmatched_fraction_in_route': safe_rate(routed_unmatched, routed_count),
        'harmed_routed_count': harmed_routed,
        'harmed_recovery_rate': safe_rate(
            harmed_routed, int(groups['matched_harmed'].sum())),
        'beneficial_routed_count': beneficial_routed,
        'beneficial_damage_rate': safe_rate(
            beneficial_routed, int(groups['matched_beneficial'].sum())),
    }


def diagnose_direction(source_name, target_name, source, target, split,
                       top_ks, routing_rates, gain_threshold):
    models = fit_models(source, split['explore_train'], gain_threshold)
    model = models['m4_plus_road_height']
    target_risk = probability(target['features'], model)
    direction = {
        'train_name': source_name,
        'train_seed': source['seed'],
        'test_name': target_name,
        'test_seed': target['seed'],
        'risk_distribution_all_heldout': risk_distributions(
            target['export'], split['held_out'], target_risk, gain_threshold),
        'policies': [],
    }
    for score_name, score_field in SCORE_FIELDS.items():
        for top_k in top_ks:
            source_eligible = topk_eligibility(
                source['export'], split['calibration'], score_field, top_k)
            target_eligible = topk_eligibility(
                target['export'], split['held_out'], score_field, top_k)
            source_risk = model['scores']
            base = {
                'eligibility_score': score_name,
                'score_field': score_field,
                'top_k': top_k,
                'source_calibration_eligibility': eligibility_diagnostics(
                    source['export'], split['calibration'], source_eligible,
                    gain_threshold),
                'target_heldout_eligibility': eligibility_diagnostics(
                    target['export'], split['held_out'], target_eligible,
                    gain_threshold),
                'target_risk_distribution_eligible': risk_distributions(
                    target['export'], split['held_out'], target_risk,
                    gain_threshold, target_eligible),
                'routes': [],
            }
            for rate in routing_rates:
                threshold = threshold_for_rate(source_risk, source_eligible, rate)
                target_route = (target_eligible & np.isfinite(target_risk)
                                & (target_risk >= threshold))
                base['routes'].append({
                    'requested_rate_within_eligible': rate,
                    'frozen_threshold': threshold,
                    **route_diagnostics(
                        target['export'], split['held_out'], target_eligible,
                        target_route, gain_threshold),
                })
            direction['policies'].append(base)
    return direction


def flatten_rows(summary):
    rows = []
    for direction in summary['directions']:
        common = {
            'train_seed': direction['train_seed'],
            'test_seed': direction['test_seed'],
        }
        for policy in direction['policies']:
            eligibility = policy['target_heldout_eligibility']
            for route in policy['routes']:
                rows.append({
                    **common,
                    'eligibility_score': policy['eligibility_score'],
                    'top_k': policy['top_k'],
                    'eligible_rate': eligibility['eligible_rate'],
                    'eligible_matched_fraction': eligibility['matched_fraction_in_eligible'],
                    'harmed_eligibility_recall': eligibility['harmed_eligibility_recall'],
                    **route,
                })
    return rows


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
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--gain_threshold', type=float, default=0.01)
    parser.add_argument('--top_k', type=int, nargs='+', default=[5, 10, 20, 30])
    parser.add_argument('--routing_rates', type=float, nargs='+',
                        default=[0.01, 0.03, 0.05, 0.10])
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

    names = list(bundles)
    summary = {
        'status': 'complete',
        'scope': 'label_blind_topk_eligibility_diagnostic_no_ap',
        'gain_threshold': args.gain_threshold,
        'top_k': sorted(set(args.top_k)),
        'routing_rates': sorted(set(args.routing_rates)),
        'split_sha256': split['sha256'],
        'directions': [],
    }
    for source_name, target_name in ((names[0], names[1]), (names[1], names[0])):
        summary['directions'].append(diagnose_direction(
            source_name, target_name, bundles[source_name], bundles[target_name],
            split, summary['top_k'], summary['routing_rates'],
            args.gain_threshold))

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    rows = flatten_rows(summary)
    with (output_dir / 'routes.csv').open(
            'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'status': 'complete', 'output_dir': str(output_dir),
                      'row_count': len(rows)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
