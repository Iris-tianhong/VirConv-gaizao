"""Cross-seed feasibility gate for background-aware proposal routing.

GT matching and XY gain are used only to construct offline labels.  Every
model input is available at inference time: detector scores, initial proposal
box geometry, and the existing label-blind geometry sidecar.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .run_frozen_geometry_policy import (
    fit_preprocessor, load_seed_bundle, read_json, transform)


TASKS = (
    'matched_vs_unmatched',
    'harmed_vs_unmatched',
    'harmed_vs_other_matched',
    'should_route_vs_all',
)


def frame_mask(export, frame_ids):
    return np.isin(
        export['frame_id'].astype(str), np.asarray(frame_ids).astype(str))[:, None]


def proposal_features(bundle):
    export = bundle['export']
    rois = export['initial_rois'].astype(np.float64)
    dimensions = np.maximum(rois[..., 3:6], 0.0)
    box = np.stack((
        rois[..., 0],
        rois[..., 1],
        rois[..., 2],
        np.log1p(np.hypot(rois[..., 0], rois[..., 1])),
        np.log1p(dimensions[..., 0]),
        np.log1p(dimensions[..., 1]),
        np.log1p(dimensions[..., 2]),
        np.sin(rois[..., 6]),
        np.cos(rois[..., 6]),
    ), axis=-1)
    scores = np.stack((
        export['scores_f_inference'].astype(np.float64),
        export['proposal_scores'].astype(np.float64),
    ), axis=-1)
    geometry = bundle['features'].astype(np.float64)
    return {
        'scores_only': scores,
        'scores_box': np.concatenate((scores, box), axis=-1),
        'scores_geometry': np.concatenate((scores, geometry), axis=-1),
        'scores_box_geometry': np.concatenate((scores, box, geometry), axis=-1),
    }


def task_labels(export, frame_ids, task, gain_threshold):
    subset = frame_mask(export, frame_ids)
    valid = subset & export['valid']
    matched = valid & export['matched']
    finite_gain = np.isfinite(export['gain'])
    safe_gain = np.where(finite_gain, export['gain'], 0.0)
    harmed = matched & finite_gain & (safe_gain > gain_threshold)
    unmatched = valid & ~export['matched']
    if task == 'matched_vs_unmatched':
        selected = valid
        positive = matched
    elif task == 'harmed_vs_unmatched':
        selected = harmed | unmatched
        positive = harmed
    elif task == 'harmed_vs_other_matched':
        selected = matched & finite_gain
        positive = harmed
    elif task == 'should_route_vs_all':
        selected = valid
        positive = harmed
    else:
        raise ValueError('unknown task: %s' % task)
    labels = positive[selected].astype(np.int64)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError('%s needs both classes' % task)
    return selected, labels


def deterministic_negative_sample(labels, max_negative_ratio, seed):
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    limit = int(max_negative_ratio * len(positive))
    if len(negative) <= limit:
        return np.arange(len(labels))
    rng = np.random.RandomState(seed)
    kept_negative = rng.choice(negative, size=limit, replace=False)
    return np.sort(np.concatenate((positive, kept_negative)))


def tail_metrics(labels, scores, rates=(0.01, 0.03, 0.05, 0.10)):
    order = np.argsort(-scores, kind='mergesort')
    positive_count = int(labels.sum())
    result = {}
    for rate in rates:
        count = max(1, int(np.ceil(rate * len(labels))))
        selected = labels[order[:count]]
        true_positive = int(selected.sum())
        result[str(rate)] = {
            'selected_count': count,
            'precision': float(true_positive / count),
            'positive_recall': float(true_positive / positive_count),
        }
    return result


def fit_and_score(source_x, source_labels, target_x, target_labels,
                  max_negative_ratio, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score

    train_indices = deterministic_negative_sample(
        source_labels, max_negative_ratio, seed)
    train_x = source_x[train_indices]
    train_y = source_labels[train_indices]
    median, mean, scale = fit_preprocessor(train_x)
    model = LogisticRegression(
        C=1.0, class_weight='balanced', solver='liblinear',
        max_iter=2000, random_state=seed)
    model.fit(transform(train_x, median, mean, scale), train_y)
    target_scores = model.predict_proba(
        transform(target_x, median, mean, scale))[:, 1]
    return {
        'train_count': int(len(train_y)),
        'train_positive_count': int(train_y.sum()),
        'test_count': int(len(target_labels)),
        'test_positive_count': int(target_labels.sum()),
        'positive_prevalence': float(target_labels.mean()),
        'roc_auc': float(roc_auc_score(target_labels, target_scores)),
        'average_precision': float(
            average_precision_score(target_labels, target_scores)),
        'top_tail': tail_metrics(target_labels, target_scores),
        'coefficient': model.coef_[0].tolist(),
        'intercept': float(model.intercept_[0]),
    }


def evaluate_direction(source_name, target_name, source, target, split,
                       gain_threshold, max_negative_ratio):
    source_features = proposal_features(source)
    target_features = proposal_features(target)
    result = {
        'train_name': source_name,
        'train_seed': source['seed'],
        'test_name': target_name,
        'test_seed': target['seed'],
        'tasks': {},
    }
    for task_index, task in enumerate(TASKS):
        source_mask, source_labels = task_labels(
            source['export'], split['explore_train'], task, gain_threshold)
        target_mask, target_labels = task_labels(
            target['export'], split['held_out'], task, gain_threshold)
        task_result = {}
        for feature_index, (feature_name, source_all) in enumerate(
                source_features.items()):
            task_result[feature_name] = fit_and_score(
                source_all[source_mask], source_labels,
                target_features[feature_name][target_mask], target_labels,
                max_negative_ratio,
                20260918 + task_index * 10 + feature_index)
        result['tasks'][task] = task_result
    return result


def flatten_results(summary):
    rows = []
    for direction in summary['directions']:
        for task, feature_results in direction['tasks'].items():
            for feature_set, result in feature_results.items():
                row = {
                    'train_seed': direction['train_seed'],
                    'test_seed': direction['test_seed'],
                    'task': task,
                    'feature_set': feature_set,
                    'test_count': result['test_count'],
                    'test_positive_count': result['test_positive_count'],
                    'positive_prevalence': result['positive_prevalence'],
                    'roc_auc': result['roc_auc'],
                    'average_precision': result['average_precision'],
                }
                for rate, metrics in result['top_tail'].items():
                    row['top_%s_precision' % rate] = metrics['precision']
                    row['top_%s_recall' % rate] = metrics['positive_recall']
                rows.append(row)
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
    parser.add_argument('--max_negative_ratio', type=float, default=20.0)
    args = parser.parse_args()
    if len(args.seed_bundle) != 2:
        raise ValueError('exactly two seed bundles are required')
    if args.max_negative_ratio <= 0:
        raise ValueError('max_negative_ratio must be positive')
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
        'scope': 'cross_seed_background_awareness_feasibility_no_ap',
        'gain_threshold': args.gain_threshold,
        'max_negative_ratio': args.max_negative_ratio,
        'split_sha256': split['sha256'],
        'directions': [],
    }
    for source_name, target_name in ((names[0], names[1]), (names[1], names[0])):
        summary['directions'].append(evaluate_direction(
            source_name, target_name, bundles[source_name], bundles[target_name],
            split, args.gain_threshold, args.max_negative_ratio))

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    rows = flatten_results(summary)
    with (output_dir / 'metrics.csv').open(
            'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'status': 'complete', 'output_dir': str(output_dir),
                      'row_count': len(rows)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
