"""Cross-seed feature ablation for AP-critical XY routing labels.

The primary label is a KITTI Car 3D-IoU rescue: Fusion XY is below 0.7 while
P-XY reaches at least 0.7.  Labels use offline GT matching, but every model
input is available at inference time.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .probe_objectness_routing_feasibility import (
    deterministic_negative_sample, tail_metrics)
from .run_frozen_geometry_policy import (
    fit_preprocessor, load_seed_bundle, read_json, transform)


TASKS = (
    'gain_harmed_vs_all',
    'critical_rescue_vs_all',
    'critical_rescue_vs_damage',
)


def frame_mask(export, frame_ids):
    return np.isin(
        export['frame_id'].astype(str), np.asarray(frame_ids).astype(str))[:, None]


def feature_sets(bundle):
    export = bundle['export']
    rois = export['initial_rois'].astype(np.float64)
    dimensions = np.maximum(rois[..., 3:6], 0.0)
    fusion = export['scores_f_inference'].astype(np.float64)[..., None]
    proposal = export['proposal_scores'].astype(np.float64)[..., None]
    scores = np.concatenate((fusion, proposal), axis=-1)
    xyz = rois[..., :3]
    log_range = np.log1p(np.hypot(rois[..., 0], rois[..., 1]))[..., None]
    size_yaw = np.stack((
        np.log1p(dimensions[..., 0]),
        np.log1p(dimensions[..., 1]),
        np.log1p(dimensions[..., 2]),
        np.sin(rois[..., 6]),
        np.cos(rois[..., 6]),
    ), axis=-1)
    box = np.concatenate((scores, xyz, log_range, size_yaw), axis=-1)
    geometry = bundle['features'].astype(np.float64)
    return {
        'd1_fusion_score': fusion,
        'd2_both_scores': scores,
        'd3_scores_xyz': np.concatenate((scores, xyz), axis=-1),
        'd4_scores_box': box,
        'd5_box_plus_counts': np.concatenate((box, geometry[..., :2]), axis=-1),
        'd6_box_plus_nonroad': np.concatenate((box, geometry[..., :3]), axis=-1),
        'd7_box_plus_road_support': np.concatenate((box, geometry[..., :5]), axis=-1),
        'd8_box_plus_road_height': np.concatenate((box, geometry), axis=-1),
    }


def crossing_masks(export, frame_ids, iou_threshold, gain_threshold):
    subset = frame_mask(export, frame_ids)
    valid = subset & export['valid']
    matched = valid & export['matched']
    finite = np.isfinite(export['iou_f']) & np.isfinite(export['iou_pxy'])
    iou_f = np.where(finite, export['iou_f'], 0.0)
    iou_pxy = np.where(finite, export['iou_pxy'], 0.0)
    gain_finite = np.isfinite(export['gain'])
    gain = np.where(gain_finite, export['gain'], 0.0)
    return {
        'valid': valid,
        'matched': matched & finite,
        'gain_harmed': matched & gain_finite & (gain > gain_threshold),
        'rescue': matched & finite & (iou_f < iou_threshold)
                  & (iou_pxy >= iou_threshold),
        'damage': matched & finite & (iou_f >= iou_threshold)
                  & (iou_pxy < iou_threshold),
        'safe': matched & finite & (iou_f >= iou_threshold)
                & (iou_pxy >= iou_threshold),
        'irrelevant': matched & finite & (iou_f < iou_threshold)
                      & (iou_pxy < iou_threshold),
    }


def task_labels(export, frame_ids, task, iou_threshold, gain_threshold):
    masks = crossing_masks(export, frame_ids, iou_threshold, gain_threshold)
    if task == 'gain_harmed_vs_all':
        selected, positive = masks['valid'], masks['gain_harmed']
    elif task == 'critical_rescue_vs_all':
        selected, positive = masks['valid'], masks['rescue']
    elif task == 'critical_rescue_vs_damage':
        selected = masks['rescue'] | masks['damage']
        positive = masks['rescue']
    else:
        raise ValueError('unknown task: %s' % task)
    labels = positive[selected].astype(np.int64)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError('%s needs both classes' % task)
    return selected, labels, {
        name: int(mask.sum()) for name, mask in masks.items()
        if name not in ('valid', 'matched')
    }


def fit_and_score(train_x, train_y, test_x, test_y,
                  max_negative_ratio, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score

    indices = deterministic_negative_sample(
        train_y, max_negative_ratio, seed)
    sampled_x, sampled_y = train_x[indices], train_y[indices]
    median, mean, scale = fit_preprocessor(sampled_x)
    model = LogisticRegression(
        C=1.0, class_weight='balanced', solver='liblinear',
        max_iter=2000, random_state=seed)
    model.fit(transform(sampled_x, median, mean, scale), sampled_y)
    scores = model.predict_proba(
        transform(test_x, median, mean, scale))[:, 1]
    return {
        'train_count_after_sampling': int(len(sampled_y)),
        'train_positive_count': int(sampled_y.sum()),
        'test_count': int(len(test_y)),
        'test_positive_count': int(test_y.sum()),
        'positive_prevalence': float(test_y.mean()),
        'roc_auc': float(roc_auc_score(test_y, scores)),
        'average_precision': float(average_precision_score(test_y, scores)),
        'top_tail': tail_metrics(test_y, scores),
    }


def evaluate_direction(source_name, target_name, source, target, split,
                       iou_threshold, gain_threshold, max_negative_ratio):
    source_features = feature_sets(source)
    target_features = feature_sets(target)
    result = {
        'train_name': source_name,
        'train_seed': source['seed'],
        'test_name': target_name,
        'test_seed': target['seed'],
        'tasks': {},
    }
    for task_index, task in enumerate(TASKS):
        source_mask, source_y, source_counts = task_labels(
            source['export'], split['explore_train'], task,
            iou_threshold, gain_threshold)
        target_mask, target_y, target_counts = task_labels(
            target['export'], split['held_out'], task,
            iou_threshold, gain_threshold)
        feature_results = {}
        for feature_name in source_features:
            feature_results[feature_name] = fit_and_score(
                source_features[feature_name][source_mask], source_y,
                target_features[feature_name][target_mask], target_y,
                max_negative_ratio,
                20260919 + task_index * 100)
        result['tasks'][task] = {
            'source_counts': source_counts,
            'target_counts': target_counts,
            'features': feature_results,
        }
    return result


def flatten(summary):
    rows = []
    for direction in summary['directions']:
        for task, task_result in direction['tasks'].items():
            for feature_name, result in task_result['features'].items():
                row = {
                    'train_seed': direction['train_seed'],
                    'test_seed': direction['test_seed'],
                    'task': task,
                    'feature_set': feature_name,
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
    parser.add_argument('--iou_threshold', type=float, default=0.7)
    parser.add_argument('--gain_threshold', type=float, default=0.01)
    parser.add_argument('--max_negative_ratio', type=float, default=20.0)
    args = parser.parse_args()
    if len(args.seed_bundle) != 2:
        raise ValueError('exactly two seed bundles are required')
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
        'scope': 'cross_seed_direct_feature_and_ap_critical_ablation_no_ap',
        'iou_threshold': args.iou_threshold,
        'gain_threshold': args.gain_threshold,
        'max_negative_ratio': args.max_negative_ratio,
        'split_sha256': split['sha256'],
        'directions': [],
    }
    for source_name, target_name in ((names[0], names[1]), (names[1], names[0])):
        summary['directions'].append(evaluate_direction(
            source_name, target_name, bundles[source_name], bundles[target_name],
            split, args.iou_threshold, args.gain_threshold,
            args.max_negative_ratio))

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    rows = flatten(summary)
    with (output_dir / 'metrics.csv').open(
            'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'status': 'complete', 'output_dir': str(output_dir),
                      'row_count': len(rows)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
