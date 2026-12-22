"""Held-out-frame cross-seed Logistic test for V7 geometry-support cues."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .screen_road_cues import binary_auc


MODEL_FEATURES = {
    'distance_only': ('distance_m',),
    'geometry_only': (
        'log1p_virtual_count',
        'log1p_lidar_count',
        'log1p_road_local_point_count',
        'road_nearest_point_xy_distance_m',
        'virtual_lidar_centroid_xy_gap_m',
        'virtual_height_p10_m',
        'initial_bottom_abs_road_residual_m',
    ),
    'distance_plus_geometry': (
        'distance_m',
        'log1p_virtual_count',
        'log1p_lidar_count',
        'log1p_road_local_point_count',
        'road_nearest_point_xy_distance_m',
        'virtual_lidar_centroid_xy_gap_m',
        'virtual_height_p10_m',
        'initial_bottom_abs_road_residual_m',
    ),
    'road_height_only': (
        'virtual_road_anomaly_ratio',
        'virtual_height_p10_m',
        'initial_bottom_abs_road_residual_m',
    ),
}


RAW_COLUMNS = (
    'frame_id', 'gt_index', 'distance_m', 'xy_gain',
    'virtual_count', 'lidar_count', 'road_local_point_count',
    'road_nearest_point_xy_distance_m',
    'virtual_lidar_centroid_xy_gap_m', 'virtual_road_anomaly_ratio',
    'virtual_height_p10_m', 'initial_bottom_abs_road_residual_m',
)


def read_rows(path):
    rows = []
    with path.open('r', newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in RAW_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise KeyError(f'{path} misses columns: {missing}')
        for source in reader:
            row = {'frame_id': source['frame_id'],
                   'gt_index': int(source['gt_index'])}
            for name in RAW_COLUMNS[2:]:
                row[name] = float(source[name])
            row['log1p_virtual_count'] = float(np.log1p(row['virtual_count']))
            row['log1p_lidar_count'] = float(np.log1p(row['lidar_count']))
            row['log1p_road_local_point_count'] = float(
                np.log1p(row['road_local_point_count']))
            rows.append(row)
    if not rows:
        raise ValueError(f'empty input: {path}')
    return rows


def split_for_frame(frame_id, heldout_fraction, split_seed):
    digest = hashlib.sha256(
        f'{split_seed}:{frame_id}'.encode('utf-8')).digest()
    value = int.from_bytes(digest[:8], 'big') / float(2 ** 64)
    return 'heldout' if value < heldout_fraction else 'train'


def matrix_and_labels(rows, features, threshold, split_name,
                      heldout_fraction, split_seed):
    selected = []
    for row in rows:
        if split_for_frame(row['frame_id'], heldout_fraction, split_seed) != split_name:
            continue
        if row['xy_gain'] > threshold:
            label = 1
        elif row['xy_gain'] < -threshold:
            label = 0
        else:
            continue
        selected.append((row, label))
    matrix = np.asarray([[row[name] for name in features]
                         for row, _ in selected], dtype=np.float64)
    labels = np.asarray([label for _, label in selected], dtype=np.int64)
    return matrix, labels


def fit_preprocessor(matrix):
    finite = np.where(np.isfinite(matrix), matrix, np.nan)
    median = np.nanmedian(finite, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    filled = np.where(np.isfinite(matrix), matrix, median)
    mean = filled.mean(axis=0)
    scale = filled.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return median, mean, scale


def transform(matrix, median, mean, scale):
    filled = np.where(np.isfinite(matrix), matrix, median)
    return (filled - mean) / scale


def bootstrap_auc_interval(labels, probabilities, seed, iterations=500):
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    rng = np.random.RandomState(seed)
    aucs = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        sampled = np.r_[rng.choice(positive, len(positive), replace=True),
                        rng.choice(negative, len(negative), replace=True)]
        aucs[index] = binary_auc(probabilities[sampled], labels[sampled])
    return [float(value) for value in np.percentile(aucs, [2.5, 97.5])]


def evaluate(labels, probabilities, bootstrap_seed):
    from sklearn.metrics import average_precision_score, roc_auc_score
    predictions = probabilities >= 0.5
    positive_recall = float(predictions[labels == 1].mean())
    negative_recall = float((~predictions[labels == 0]).mean())
    return {
        'count': int(len(labels)),
        'positive_count': int(labels.sum()),
        'positive_rate': float(labels.mean()),
        'roc_auc': float(roc_auc_score(labels, probabilities)),
        'roc_auc_bootstrap_ci95': bootstrap_auc_interval(
            labels, probabilities, bootstrap_seed),
        'average_precision': float(average_precision_score(labels, probabilities)),
        'balanced_accuracy_at_0p5': (positive_recall + negative_recall) / 2,
    }


def run_direction(source_name, source_rows, datasets, threshold,
                  heldout_fraction, split_seed):
    from sklearn.linear_model import LogisticRegression

    result = {}
    for model_name, features in MODEL_FEATURES.items():
        train_x, train_y = matrix_and_labels(
            source_rows, features, threshold, 'train',
            heldout_fraction, split_seed)
        if len(np.unique(train_y)) != 2:
            raise RuntimeError(
                f'{source_name}/{threshold}/{model_name}: training has one class')
        median, mean, scale = fit_preprocessor(train_x)
        train_x = transform(train_x, median, mean, scale)
        model = LogisticRegression(
            C=1.0, class_weight='balanced', max_iter=2000,
            solver='liblinear', random_state=split_seed)
        model.fit(train_x, train_y)
        evaluations = {}
        for target_name, target_rows in datasets.items():
            test_x, test_y = matrix_and_labels(
                target_rows, features, threshold, 'heldout',
                heldout_fraction, split_seed)
            probabilities = model.predict_proba(
                transform(test_x, median, mean, scale))[:, 1]
            bootstrap_seed = int.from_bytes(hashlib.sha256(
                f'{source_name}:{target_name}:{threshold}:{model_name}'.encode(
                    'utf-8')).digest()[:4], 'big')
            evaluations[target_name] = evaluate(
                test_y, probabilities, bootstrap_seed)
        result[model_name] = {
            'features': list(features),
            'train_count': int(len(train_y)),
            'train_positive_count': int(train_y.sum()),
            'coefficients': {
                feature: float(value)
                for feature, value in zip(features, model.coef_[0])
            },
            'intercept': float(model.intercept_[0]),
            'heldout_evaluations': evaluations,
        }
    return result


def write_report(summary, path):
    lines = [
        '# V7 held-out cross-seed geometry Logistic', '',
        f"Held-out frame fraction: {summary['heldout_fraction']}",
        f"Split seed: {summary['split_seed']}", '',
        '| Threshold | Train seed | Model | Test seed | N | ROC AUC [95% CI] | AP | Balanced acc. |',
        '|---:|---|---|---|---:|---:|---:|---:|',
    ]
    for threshold, directions in summary['thresholds'].items():
        for source_name, models in directions.items():
            for model_name, model in models.items():
                for target_name, metrics in model['heldout_evaluations'].items():
                    lines.append(
                        f"| {threshold} | {source_name} | {model_name} | {target_name} | "
                        f"{metrics['count']} | {metrics['roc_auc']:.4f} "
                        f"[{metrics['roc_auc_bootstrap_ci95'][0]:.4f}, "
                        f"{metrics['roc_auc_bootstrap_ci95'][1]:.4f}] | "
                        f"{metrics['average_precision']:.4f} | "
                        f"{metrics['balanced_accuracy_at_0p5']:.4f} |")
    lines.extend([
        '',
        'Cross-seed means the model is fitted on one detector seed and evaluated on held-out frames from the other seed.',
        'The validation scenes are still from the same KITTI split, so this is a robustness screen rather than final generalization evidence.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_named_path(value):
    if '=' not in value:
        raise argparse.ArgumentTypeError('dataset must be NAME=PATH')
    name, raw_path = value.split('=', 1)
    return name, Path(raw_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', action='append', type=parse_named_path,
                        required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--thresholds', type=float, nargs='+',
                        default=[0.005, 0.01, 0.03])
    parser.add_argument('--heldout_fraction', type=float, default=0.3)
    parser.add_argument('--split_seed', type=int, default=20260917)
    args = parser.parse_args()
    if len(args.dataset) != 2:
        raise ValueError('exactly two seed datasets are required')
    if not 0 < args.heldout_fraction < 1:
        raise ValueError('heldout_fraction must be between 0 and 1')
    datasets = {name: read_rows(path) for name, path in args.dataset}
    if len(datasets) != 2:
        raise ValueError('dataset names must be unique')
    summary = {
        'status': 'complete',
        'heldout_fraction': args.heldout_fraction,
        'split_seed': args.split_seed,
        'neutral_samples': 'excluded independently at each threshold',
        'thresholds': {},
    }
    for threshold in sorted(set(args.thresholds)):
        if threshold <= 0:
            raise ValueError('thresholds must be positive')
        summary['thresholds'][str(threshold)] = {
            source_name: run_direction(
                source_name, source_rows, datasets, threshold,
                args.heldout_fraction, args.split_seed)
            for source_name, source_rows in datasets.items()
        }
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, output_dir / 'report.md')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
