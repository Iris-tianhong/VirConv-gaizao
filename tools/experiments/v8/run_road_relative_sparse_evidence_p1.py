"""VP-GP-P1 frozen cross-seed road-relative sparse-evidence test."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.experiments.v7.diagnose_vp_geometry_distortion import load_export
from tools.experiments.v7.export_all_proposal_geometry import sha256_file
from tools.experiments.v7.run_multisplit_d4_robustness import (
    DEFAULT_SPLIT_SEEDS, make_frame_split)
from .export_road_relative_sparse_features_p1 import (
    BASE_FEATURES, RAW_FEATURES, ROAD_FEATURES)


DISTANCE_SLICES = ('0-15m', '15-30m', '30-45m', '45m+')
MODEL_FEATURES = {
    'M0_base': BASE_FEATURES,
    'M1_raw_z': BASE_FEATURES + RAW_FEATURES,
    'M2_road_relative': BASE_FEATURES + ROAD_FEATURES,
}


def parse_bundle(value):
    parts = value.split('=')
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError(
            'expected NAME=PROPOSALS_NPZ=FEATURE_DIR')
    return parts[0], Path(parts[1]), Path(parts[2])


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_bundle(proposal_path, feature_dir):
    proposal_path = proposal_path.resolve()
    feature_dir = feature_dir.resolve()
    export = load_export(proposal_path)
    summary = read_json(feature_dir / 'summary.json')
    if summary.get('status') != 'complete':
        raise ValueError('feature export is not complete: %s' % feature_dir)
    if summary.get('proposal_npz_sha256') != sha256_file(proposal_path):
        raise ValueError('feature sidecar belongs to another proposal export')
    sidecar_path = feature_dir / 'road_relative_sparse_features_p1.npz'
    with np.load(sidecar_path, allow_pickle=False) as data:
        required = ('frame_id', 'valid', 'processed_frame', 'features',
                    'feature_names', 'vp_count', 'lidar_count',
                    'proposal_npz_sha256', 'point_selection_scale')
        missing = [name for name in required if name not in data.files]
        if missing:
            raise KeyError('feature sidecar misses: %s' % missing)
        sidecar = {name: data[name] for name in required}
    if str(sidecar['proposal_npz_sha256']) != sha256_file(proposal_path):
        raise ValueError('feature NPZ hash mismatch')
    if not np.isclose(float(sidecar['point_selection_scale']), 1.2):
        raise ValueError('P1 requires exact 1.2x point selection')
    if not np.array_equal(sidecar['frame_id'].astype(str), export['frame_id'].astype(str)):
        raise ValueError('feature/proposal frame order mismatch')
    if not np.array_equal(sidecar['valid'], export['valid']):
        raise ValueError('feature/proposal validity mismatch')
    if not np.all(sidecar['processed_frame']):
        raise ValueError('feature export has unprocessed frames')
    names = tuple(str(value) for value in sidecar['feature_names'])
    expected = set(sum((tuple(value) for value in MODEL_FEATURES.values()), ()))
    missing_features = sorted(expected - set(names))
    if missing_features:
        raise KeyError('feature sidecar misses model features: %s' % missing_features)
    if sidecar['features'].shape != export['valid'].shape + (len(names),):
        raise ValueError('feature matrix shape mismatch')
    return {'export': export, 'sidecar': sidecar,
            'feature_index': {name: index for index, name in enumerate(names)},
            'proposal_path': proposal_path, 'feature_dir': feature_dir}


def distance_labels(distances):
    values = np.asarray(distances, dtype=np.float64)
    labels = np.full(values.shape, -1, dtype=np.int8)
    labels[(values >= 0) & (values < 15)] = 0
    labels[(values >= 15) & (values < 30)] = 1
    labels[(values >= 30) & (values < 45)] = 2
    labels[values >= 45] = 3
    return labels


def frame_mask(frame_ids, selected_frames):
    selected = set(str(value) for value in selected_frames)
    return np.asarray([str(value) in selected for value in frame_ids])


def calibrate_support(bundle, calibration_frames, percentile=20.0):
    export, sidecar = bundle['export'], bundle['sidecar']
    frames = frame_mask(export['frame_id'], calibration_frames)[:, None]
    matched = export['valid'] & export['matched'] & frames
    distances = np.linalg.norm(export['initial_rois'][..., :2], axis=2)
    labels = distance_labels(distances)
    rows = []
    for index, name in enumerate(DISTANCE_SLICES):
        selected = matched & (labels == index)
        vp = sidecar['vp_count'][selected]
        lidar = sidecar['lidar_count'][selected]
        if len(vp) < 20:
            raise ValueError('too few calibration matches in %s' % name)
        rows.append({
            'distance_slice': name, 'calibration_count': int(len(vp)),
            'vp_p20': float(np.percentile(vp, percentile)),
            'lidar_p20': float(np.percentile(lidar, percentile)),
        })
    return rows


def support_mask(bundle, thresholds):
    export, sidecar = bundle['export'], bundle['sidecar']
    distances = np.linalg.norm(export['initial_rois'][..., :2], axis=2)
    labels = distance_labels(distances)
    vp_threshold = np.asarray([row['vp_p20'] for row in thresholds])
    lidar_threshold = np.asarray([row['lidar_p20'] for row in thresholds])
    valid_distance = labels >= 0
    safe_labels = np.maximum(labels, 0)
    return (export['valid'] & valid_distance
            & (sidecar['vp_count'] < vp_threshold[safe_labels])
            & (sidecar['lidar_count'] < lidar_threshold[safe_labels]))


def quantile_edges(values, parts=3):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        raise ValueError('cannot calibrate bins from no values')
    return np.asarray(np.percentile(values, np.linspace(0, 100, parts + 1)[1:-1]),
                      dtype=np.float64)


def stable_order(frame_ids, proposal_indices, salt):
    keys = []
    for frame_id, proposal_index in zip(frame_ids, proposal_indices):
        digest = hashlib.sha256(('%s:%s:%s' % (
            salt, frame_id, int(proposal_index))).encode('utf-8')).digest()
        keys.append(int.from_bytes(digest[:8], 'big'))
    return np.argsort(np.asarray(keys, dtype=np.uint64), kind='mergesort')


def cohort_rows(bundle, frames, low_low, score_edges, volume_edges, salt):
    export, sidecar = bundle['export'], bundle['sidecar']
    frame_selected = frame_mask(export['frame_id'], frames)[:, None]
    selected = export['valid'] & frame_selected
    if low_low is not None:
        selected &= low_low
    frame_index, proposal_index = np.nonzero(selected)
    labels = export['matched'][frame_index, proposal_index].astype(np.int64)
    distances = np.linalg.norm(
        export['initial_rois'][frame_index, proposal_index, :2], axis=1)
    distance_bin = distance_labels(distances)
    scores = export['proposal_scores'][frame_index, proposal_index]
    boxes = export['initial_rois'][frame_index, proposal_index]
    log_volume = np.log(np.maximum(np.prod(boxes[:, 3:6], axis=1), 1e-6))
    score_bin = np.searchsorted(score_edges, scores, side='right')
    volume_bin = np.searchsorted(volume_edges, log_volume, side='right')
    strata = distance_bin * 9 + score_bin * 3 + volume_bin
    keep = []
    for stratum in np.unique(strata):
        cell = np.flatnonzero(strata == stratum)
        positive = cell[labels[cell] == 1]
        negative = cell[labels[cell] == 0]
        count = min(len(positive), len(negative))
        if not count:
            continue
        positive_order = stable_order(
            export['frame_id'][frame_index[positive]], proposal_index[positive],
            salt + ':p:%d' % int(stratum))
        negative_order = stable_order(
            export['frame_id'][frame_index[negative]], proposal_index[negative],
            salt + ':n:%d' % int(stratum))
        keep.extend(positive[positive_order[:count]].tolist())
        keep.extend(negative[negative_order[:count]].tolist())
    keep = np.asarray(sorted(keep), dtype=np.int64)
    if not len(keep):
        raise RuntimeError('matched cohort is empty')
    return {
        'frame_index': frame_index[keep],
        'proposal_index': proposal_index[keep],
        'labels': labels[keep], 'distance_bin': distance_bin[keep],
        'candidate_positive': int(labels.sum()),
        'candidate_negative': int((labels == 0).sum()),
        'matched_per_class': int(len(keep) // 2),
    }


def fit_preprocessor(matrix):
    finite = np.where(np.isfinite(matrix), matrix, np.nan)
    median = np.nanmedian(finite, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    filled = np.where(np.isfinite(matrix), matrix, median)
    mean, scale = filled.mean(axis=0), filled.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return median, mean, scale


def transform(matrix, preprocessor):
    median, mean, scale = preprocessor
    return (np.where(np.isfinite(matrix), matrix, median) - mean) / scale


def feature_matrix(bundle, cohort, feature_names):
    indices = [bundle['feature_index'][name] for name in feature_names]
    return bundle['sidecar']['features'][
        cohort['frame_index'], cohort['proposal_index']][:, indices]


def classification_metrics(labels, probabilities):
    from sklearn.metrics import average_precision_score, roc_auc_score
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if len(np.unique(labels)) != 2:
        return {'count': int(len(labels)), 'positive_count': int(labels.sum()),
                'average_precision': None, 'roc_auc': None,
                'precision_top_5pct': None, 'precision_top_10pct': None}
    result = {
        'count': int(len(labels)), 'positive_count': int(labels.sum()),
        'average_precision': float(average_precision_score(labels, probabilities)),
        'roc_auc': float(roc_auc_score(labels, probabilities)),
    }
    order = np.argsort(-probabilities, kind='mergesort')
    for percentage in (5, 10):
        count = max(1, int(np.ceil(len(labels) * percentage / 100.0)))
        result['precision_top_%dpct' % percentage] = float(labels[order[:count]].mean())
    return result


def calibrate_matching_edges(bundle, calibration_frames, low_low):
    export = bundle['export']
    frames = frame_mask(export['frame_id'], calibration_frames)[:, None]
    selected = export['valid'] & export['matched'] & frames & low_low
    scores = export['proposal_scores'][selected]
    boxes = export['initial_rois'][selected]
    volumes = np.log(np.maximum(np.prod(boxes[:, 3:6], axis=1), 1e-6))
    if len(scores) < 30:
        raise ValueError('too few low-low calibration positives for matching')
    return quantile_edges(scores), quantile_edges(volumes)


def evaluate_subset(labels, probabilities, distance_bin, subset):
    if subset == 'all':
        selected = np.ones(len(labels), dtype=bool)
    else:
        selected = distance_bin == DISTANCE_SLICES.index(subset)
    return classification_metrics(labels[selected], probabilities[selected])


def run_model(train_bundle, train_cohort, test_bundle, test_cohort,
              model_name, split_seed):
    from sklearn.linear_model import LogisticRegression
    names = MODEL_FEATURES[model_name]
    train_x = feature_matrix(train_bundle, train_cohort, names)
    test_x = feature_matrix(test_bundle, test_cohort, names)
    preprocessor = fit_preprocessor(train_x)
    model = LogisticRegression(
        C=1.0, class_weight='balanced', max_iter=2000,
        solver='liblinear', random_state=split_seed)
    model.fit(transform(train_x, preprocessor), train_cohort['labels'])
    probabilities = model.predict_proba(transform(test_x, preprocessor))[:, 1]
    return probabilities, {
        name: float(value) for name, value in zip(names, model.coef_[0])}


def aggregate(rows):
    groups = {}
    for row in rows:
        key = (row['train_seed'], row['test_seed'], row['cross_seed'],
               row['cohort'], row['distance_slice'], row['model'])
        groups.setdefault(key, []).append(row)
    output = []
    for key, items in sorted(groups.items()):
        ap = [item['average_precision'] for item in items
              if item['average_precision'] is not None]
        top = [item['precision_top_10pct'] for item in items
               if item['precision_top_10pct'] is not None]
        output.append({
            'train_seed': key[0], 'test_seed': key[1], 'cross_seed': key[2],
            'cohort': key[3], 'distance_slice': key[4], 'model': key[5],
            'split_count': len(items),
            'average_precision_mean': float(np.mean(ap)) if ap else None,
            'average_precision_std': (float(np.std(ap, ddof=1))
                                       if len(ap) > 1 else 0.0 if ap else None),
            'precision_top_10pct_mean': float(np.mean(top)) if top else None,
        })
    return output


def index_aggregate(rows):
    return {(row['train_seed'], row['test_seed'], row['cohort'],
             row['distance_slice'], row['model']): row for row in rows
            if row['cross_seed']}


def build_gate(aggregate_rows, seed_names):
    index = index_aggregate(aggregate_rows)
    directions = [(seed_names[0], seed_names[1]),
                  (seed_names[1], seed_names[0])]
    def metric(direction, cohort, distance, model, name='average_precision_mean'):
        return index[(direction[0], direction[1], cohort, distance, model)][name]
    def greater(left, right):
        return left is not None and right is not None and left > right
    direction_m2_gt_m0 = all(
        greater(metric(direction, 'low_low', 'all', 'M2_road_relative'),
                metric(direction, 'low_low', 'all', 'M0_base'))
        for direction in directions)
    far_m2_gt_m0 = all(
        greater(metric(direction, 'low_low', distance, 'M2_road_relative'),
                metric(direction, 'low_low', distance, 'M0_base'))
        for direction in directions for distance in ('30-45m', '45m+'))
    low_values = [(metric(d, 'low_low', 'all', 'M2_road_relative'),
                   metric(d, 'low_low', 'all', 'M0_base')) for d in directions]
    all_values = [(metric(d, 'all_support', 'all', 'M2_road_relative'),
                   metric(d, 'all_support', 'all', 'M0_base')) for d in directions]
    low_low_more_than_all = (
        all(left is not None and right is not None
            for left, right in low_values + all_values)
        and np.mean([left - right for left, right in low_values])
        > np.mean([left - right for left, right in all_values]))
    top_tail_better = all(
        greater(metric(direction, 'low_low', 'all', 'M2_road_relative',
                       'precision_top_10pct_mean'),
                metric(direction, 'low_low', 'all', 'M0_base',
                       'precision_top_10pct_mean')) for direction in directions)
    m2_gt_m1 = all(
        greater(metric(direction, 'low_low', 'all', 'M2_road_relative'),
                metric(direction, 'low_low', 'all', 'M1_raw_z'))
        for direction in directions)
    split_consistency = all(
        row['split_count'] == 5 for row in aggregate_rows if row['cross_seed'])
    criteria = {
        'cross_seed_M2_gt_M0_both_directions': bool(direction_m2_gt_m0),
        'far_30_45_and_45plus_M2_gt_M0_both_directions': bool(far_m2_gt_m0),
        'low_low_delta_exceeds_all_support_delta': bool(low_low_more_than_all),
        'top10_precision_M2_gt_M0_both_directions': bool(top_tail_better),
        'cross_seed_M2_gt_M1_both_directions': bool(m2_gt_m1),
        'five_split_protocol_complete': bool(split_consistency),
    }
    passed = sum(criteria.values())
    decision = ('go' if passed >= 5 and direction_m2_gt_m0 and m2_gt_m1
                else 'no_go')
    return {'decision': decision, 'passed_criteria': int(passed),
            'criterion_count': len(criteria), 'criteria': criteria}


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(summary, path):
    lines = [
        '# VP-GP-P1 Road-Relative Sparse Evidence Test', '',
        'Decision: **%s** (%d/%d criteria)' % (
            summary['gate']['decision'], summary['gate']['passed_criteria'],
            summary['gate']['criterion_count']), '',
        'Primary task: balanced case-control classification of matched Car proposals versus background.',
        'Negative controls are matched by distance slice, initial-score tertile, and box-volume tertile.',
        'Support and matching thresholds use source-seed calibration frames only.', '',
        '| Train | Test | Cohort | Distance | Model | AP mean | Top-10% precision |',
        '|---|---|---|---|---|---:|---:|',
    ]
    for row in summary['aggregate']:
        if not row['cross_seed']:
            continue
        lines.append('| %s | %s | %s | %s | %s | %s | %s |' % (
            row['train_seed'], row['test_seed'], row['cohort'],
            row['distance_slice'], row['model'],
            ('%.4f' % row['average_precision_mean']
             if row['average_precision_mean'] is not None else 'NA'),
            ('%.4f' % row['precision_top_10pct_mean']
             if row['precision_top_10pct_mean'] is not None else 'NA')))
    lines.extend(['', '## Frozen gate', ''])
    for name, passed in summary['gate']['criteria'].items():
        lines.append('- [%s] %s' % ('x' if passed else ' ', name))
    lines.extend([
        '', 'AUPRC and top-tail precision are for the balanced matched cohort, not deployment prevalence.',
        'This is a no-training feature screen on KITTI val, not an AP result or cross-dataset result.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed_bundle', action='append', type=parse_bundle,
                        required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--split_seeds', type=int, nargs='+',
                        default=list(DEFAULT_SPLIT_SEEDS))
    parser.add_argument('--support_percentile', type=float, default=20.0)
    return parser.parse_args()


def main():
    args = parse_args()
    if len(args.seed_bundle) != 2:
        raise ValueError('exactly two --seed_bundle values are required')
    bundles = {name: load_bundle(proposal, feature_dir)
               for name, proposal, feature_dir in args.seed_bundle}
    seed_names = list(bundles)
    if len(bundles) != 2:
        raise ValueError('seed names must be unique')
    frame_sets = [set(bundle['export']['frame_id'].astype(str))
                  for bundle in bundles.values()]
    if frame_sets[0] != frame_sets[1] or len(frame_sets[0]) != 3769:
        raise ValueError('P1 requires the same 3769-frame universe for both seeds')

    rows, threshold_rows, cohort_rows_output, coefficient_rows = [], [], [], []
    for split_seed in args.split_seeds:
        print('[VP-GP-P1 evaluate] split_seed=%d' % split_seed, flush=True)
        split = make_frame_split(sorted(frame_sets[0]), split_seed)
        for train_name in seed_names:
            print('[VP-GP-P1 evaluate] train_seed=%s' % train_name, flush=True)
            train_bundle = bundles[train_name]
            thresholds = calibrate_support(
                train_bundle, split['calibration'], args.support_percentile)
            for item in thresholds:
                threshold_rows.append({'split_seed': split_seed,
                                       'train_seed': train_name, **item})
            low_masks = {name: support_mask(bundle, thresholds)
                         for name, bundle in bundles.items()}
            score_edges, volume_edges = calibrate_matching_edges(
                train_bundle, split['calibration'], low_masks[train_name])
            for cohort_name in ('low_low', 'all_support'):
                train_low = low_masks[train_name] if cohort_name == 'low_low' else None
                train_cohort = cohort_rows(
                    train_bundle, split['calibration'], train_low,
                    score_edges, volume_edges,
                    '%d:%s:%s:train' % (split_seed, train_name, cohort_name))
                for test_name in seed_names:
                    test_low = low_masks[test_name] if cohort_name == 'low_low' else None
                    test_cohort = cohort_rows(
                        bundles[test_name], split['held_out'], test_low,
                        score_edges, volume_edges,
                        '%d:%s:%s:%s:test' % (
                            split_seed, train_name, test_name, cohort_name))
                    cohort_rows_output.append({
                        'split_seed': split_seed, 'train_seed': train_name,
                        'test_seed': test_name, 'cohort': cohort_name,
                        'train_matched_per_class': train_cohort['matched_per_class'],
                        'test_matched_per_class': test_cohort['matched_per_class'],
                        'test_candidate_positive': test_cohort['candidate_positive'],
                        'test_candidate_negative': test_cohort['candidate_negative'],
                    })
                    for model_name in ('M0_base', 'M1_raw_z', 'M2_road_relative'):
                        probabilities, coefficients = run_model(
                            train_bundle, train_cohort, bundles[test_name],
                            test_cohort, model_name, split_seed)
                        for feature, coefficient in coefficients.items():
                            coefficient_rows.append({
                                'split_seed': split_seed, 'train_seed': train_name,
                                'cohort': cohort_name, 'model': model_name,
                                'feature': feature, 'coefficient': coefficient})
                        for distance in ('all',) + DISTANCE_SLICES:
                            metrics = evaluate_subset(
                                test_cohort['labels'], probabilities,
                                test_cohort['distance_bin'], distance)
                            rows.append({
                                'split_seed': split_seed,
                                'split_sha256': split['sha256'],
                                'train_seed': train_name, 'test_seed': test_name,
                                'cross_seed': train_name != test_name,
                                'cohort': cohort_name,
                                'distance_slice': distance, 'model': model_name,
                                **metrics,
                            })

    aggregate_rows = aggregate(rows)
    gate = build_gate(aggregate_rows, seed_names)
    summary = {
        'status': 'complete', 'experiment': 'VP-GP-P1',
        'scope': 'frozen five-split cross-seed Logistic feature screen',
        'seed_names': seed_names, 'split_seeds': list(args.split_seeds),
        'support_definition': 'vp_count < source calibration P20 AND lidar_count < source calibration P20, per distance slice',
        'negative_matching': '1:1 within distance slice x source-calibrated score tertile x source-calibrated log-volume tertile',
        'point_selection': 'exact 1.2x initial proposal',
        'models': {name: list(features) for name, features in MODEL_FEATURES.items()},
        'aggregate': aggregate_rows, 'gate': gate,
        'limitations': [
            'balanced case-control precision is not deployment precision',
            'same KITTI val scenes across detector seeds',
            'feature screen only; no detector training and no KITTI AP',
        ],
    }
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / 'per_split_metrics.csv', rows)
    write_csv(output_dir / 'aggregate.csv', aggregate_rows)
    write_csv(output_dir / 'support_thresholds.csv', threshold_rows)
    write_csv(output_dir / 'cohort_counts.csv', cohort_rows_output)
    write_csv(output_dir / 'coefficients.csv', coefficient_rows)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, output_dir / 'report.md')
    print(json.dumps({'status': 'complete', 'experiment': 'VP-GP-P1',
                      'gate': gate}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
