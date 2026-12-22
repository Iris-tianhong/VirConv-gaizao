"""Offline routing-composition gate for background-aware frozen policies.

This compares a two-stage score, P(object) * P(harm | object), with direct
all-proposal routing classifiers.  Thresholds are selected on the source
seed's calibration frames and applied unchanged to the other seed's held-out
frames.  No AP evaluation or detector training is performed.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .diagnose_eligible_geometry_policy import route_diagnostics
from .probe_objectness_routing_feasibility import (
    deterministic_negative_sample, proposal_features, task_labels)
from .run_frozen_geometry_policy import (
    fit_models, fit_preprocessor, load_seed_bundle, probability, read_json,
    threshold_for_rate, transform)


def fit_binary_probability(source_x, source_y, matrices,
                           max_negative_ratio=None, seed=20260918):
    from sklearn.linear_model import LogisticRegression

    indices = np.arange(len(source_y))
    if max_negative_ratio is not None:
        indices = deterministic_negative_sample(
            source_y, max_negative_ratio, seed)
    train_x, train_y = source_x[indices], source_y[indices]
    median, mean, scale = fit_preprocessor(train_x)
    model = LogisticRegression(
        C=1.0, class_weight='balanced', solver='liblinear',
        max_iter=2000, random_state=seed)
    model.fit(transform(train_x, median, mean, scale), train_y)
    outputs = []
    for matrix in matrices:
        outputs.append(model.predict_proba(
            transform(matrix, median, mean, scale))[:, 1])
    return outputs


def subset_flat(matrix, mask):
    return matrix[mask]


def score_maps(source, target, split, gain_threshold, max_negative_ratio):
    source_sets = proposal_features(source)
    target_sets = proposal_features(target)
    source_valid = (np.isin(source['export']['frame_id'].astype(str),
                            np.asarray(split['calibration']).astype(str))[:, None]
                    & source['export']['valid'])
    target_valid = (np.isin(target['export']['frame_id'].astype(str),
                            np.asarray(split['held_out']).astype(str))[:, None]
                    & target['export']['valid'])

    obj_train_mask, obj_train_y = task_labels(
        source['export'], split['explore_train'],
        'matched_vs_unmatched', gain_threshold)
    obj_source, obj_target = fit_binary_probability(
        subset_flat(source_sets['scores_box'], obj_train_mask), obj_train_y,
        [subset_flat(source_sets['scores_box'], source_valid),
         subset_flat(target_sets['scores_box'], target_valid)],
        seed=20260918)

    direct_train_mask, direct_train_y = task_labels(
        source['export'], split['explore_train'],
        'should_route_vs_all', gain_threshold)
    direct = {}
    for index, feature_name in enumerate(
            ('scores_box', 'scores_box_geometry')):
        direct[feature_name] = fit_binary_probability(
            subset_flat(source_sets[feature_name], direct_train_mask),
            direct_train_y,
            [subset_flat(source_sets[feature_name], source_valid),
             subset_flat(target_sets[feature_name], target_valid)],
            max_negative_ratio=max_negative_ratio,
            seed=20260928 + index)

    source_shape = source['export']['valid'].shape
    target_shape = target['export']['valid'].shape

    def expand(values, mask, shape):
        result = np.full(shape, np.nan, dtype=np.float64)
        result[mask] = values
        return result

    source_obj = expand(obj_source, source_valid, source_shape)
    target_obj = expand(obj_target, target_valid, target_shape)
    maps = {
        'objectness_only': (source_obj, target_obj),
        'direct_scores_box': (
            expand(direct['scores_box'][0], source_valid, source_shape),
            expand(direct['scores_box'][1], target_valid, target_shape)),
        'direct_scores_box_geometry': (
            expand(direct['scores_box_geometry'][0], source_valid, source_shape),
            expand(direct['scores_box_geometry'][1], target_valid, target_shape)),
    }
    harm_models = fit_models(source, split['explore_train'], gain_threshold)
    for model_name, model in harm_models.items():
        target_harm = probability(target['features'], model)
        maps['product_' + model_name] = (
            source_obj * model['scores'], target_obj * target_harm)
    return maps, source_valid, target_valid


def diagnose_direction(source_name, target_name, source, target, split,
                       rates, gain_threshold, max_negative_ratio):
    maps, source_valid, target_valid = score_maps(
        source, target, split, gain_threshold, max_negative_ratio)
    policies = []
    for policy_name, (source_scores, target_scores) in maps.items():
        for rate in rates:
            threshold = threshold_for_rate(source_scores, source_valid, rate)
            finite_scores = np.isfinite(target_scores)
            safe_scores = np.where(finite_scores, target_scores, -np.inf)
            route = target_valid & finite_scores & (safe_scores >= threshold)
            gain = target['export']['gain']
            finite_gain = np.isfinite(gain)
            safe_gain = np.where(finite_gain, gain, 0.0)
            matched = target['export']['matched'] & finite_gain
            positive = route & matched & (safe_gain > gain_threshold)
            negative = route & matched & (safe_gain < -gain_threshold)
            policies.append({
                'policy': policy_name,
                'requested_source_rate': rate,
                'frozen_threshold': threshold,
                **route_diagnostics(
                    target['export'], split['held_out'], target_valid, route,
                    gain_threshold),
                'selected_positive_gain_sum': float(gain[positive].sum()),
                'selected_negative_gain_sum': float(gain[negative].sum()),
                'selected_net_gain_sum': float(
                    gain[positive].sum() + gain[negative].sum()),
            })
    return {
        'train_name': source_name,
        'train_seed': source['seed'],
        'test_name': target_name,
        'test_seed': target['seed'],
        'policies': policies,
    }


def flatten(summary):
    rows = []
    for direction in summary['directions']:
        for policy in direction['policies']:
            rows.append({
                'train_seed': direction['train_seed'],
                'test_seed': direction['test_seed'],
                **policy,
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
    parser.add_argument('--routing_rates', type=float, nargs='+',
                        default=[0.01, 0.03, 0.05, 0.10])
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

    names = list(bundles)
    summary = {
        'status': 'complete',
        'scope': 'background_aware_frozen_routing_composition_no_ap',
        'gain_threshold': args.gain_threshold,
        'routing_rates': sorted(set(args.routing_rates)),
        'split_sha256': split['sha256'],
        'directions': [],
    }
    for source_name, target_name in ((names[0], names[1]), (names[1], names[0])):
        summary['directions'].append(diagnose_direction(
            source_name, target_name, bundles[source_name], bundles[target_name],
            split, summary['routing_rates'], args.gain_threshold,
            args.max_negative_ratio))

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    rows = flatten(summary)
    with (output_dir / 'routes.csv').open(
            'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'status': 'complete', 'output_dir': str(output_dir),
                      'row_count': len(rows)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
