"""Fit seed1024 V6-P1 Logistic model and calibrate Dxy/Logistic routing."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .v6_quick_oracle import extract_detection_row, validate_equivalence, write_json
from .v6_xy_predictability import (
    FEATURE_NAMES, candidate_thresholds, choose_calibration_candidate,
    logistic_probability, policy_features, route_mask, verify_frame_split,
)
from .v6_xy_route_eval import (
    build_eval_context, evaluate_route, evaluate_saved_original, load_export,
    load_original_annotations,
)


def encode_threshold(value):
    value = float(value)
    if np.isposinf(value):
        return 'inf'
    if np.isneginf(value):
        return '-inf'
    return value


def train_statistics(export, train_mask):
    matched = train_mask & export['matched']
    gain = export['gain'][matched]
    positive = gain > 0
    negative = gain < 0
    return {
        'all_valid_count': int(train_mask.sum()),
        'policy_positive_count': int(export['route_label'][train_mask].sum()),
        'matched_positive_count': int(matched.sum()),
        'matched_policy_positive_rate': (
            None if len(gain) == 0 else float(positive.mean())),
        'p_gain_gt_0_01': None if len(gain) == 0 else float((gain > .01).mean()),
        'p_gain_gt_0_03': None if len(gain) == 0 else float((gain > .03).mean()),
        'p_gain_gt_0_05': None if len(gain) == 0 else float((gain > .05).mean()),
        'mean_positive_gain': (
            None if not positive.any() else float(gain[positive].mean())),
        'mean_negative_loss': (
            None if not negative.any() else float((-gain[negative]).mean())),
        'gain_histogram': {
            'counts': np.histogram(gain, bins=100, range=(-.2, .2))[0].tolist(),
            'edges': np.linspace(-.2, .2, 101).tolist(),
            'underflow': int((gain < -.2).sum()),
            'overflow': int((gain > .2).sum()),
        },
    }


def calibrate(name, scores, directions, export, calibration_frames, calibration_mask,
              dataset, post_cfg, info_position, baseline_row):
    rows = []
    thresholds = candidate_thresholds(scores[calibration_mask])
    for direction in directions:
        for threshold in thresholds:
            route = route_mask(scores.reshape(-1), export['valid'].reshape(-1),
                               direction, threshold).reshape(export['valid'].shape)
            _, result, _ = evaluate_route(
                dataset, post_cfg, info_position, export, calibration_frames, route)
            metric = extract_detection_row(result)
            rows.append({
                'model': name,
                'direction': direction,
                'threshold': float(threshold),
                'ap_3d_moderate': metric['3d_moderate'],
                'routed_count': int((route & calibration_mask).sum()),
                'routing_rate': float(
                    (route & calibration_mask).sum() / calibration_mask.sum()),
                'bev_delta_abs': abs(
                    metric['bev_moderate'] - baseline_row['bev_moderate']),
                **metric,
            })
    return choose_calibration_candidate(rows), rows


def main():
    parser = argparse.ArgumentParser(description='Fit/calibrate V6-P1 on seed1024')
    parser.add_argument('--export_dir', required=True)
    parser.add_argument('--split_file', required=True)
    parser.add_argument('--cfg_file', default='tools/cfgs/models/kitti/VirConv-T.yaml')
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    export_dir = Path(args.export_dir)
    export = load_export(export_dir / 'proposals.npz')
    if int(export['seed']) != 1024:
        raise ValueError('V6-P1 fitting is allowed only on seed1024')
    if len(export['frame_id']) != 3769:
        raise ValueError('V6-P1 fitting requires a full 3769-frame export')
    split = json.loads(Path(args.split_file).read_text(encoding='utf-8'))
    verify_frame_split(split)
    if str(export['split_sha256']) != split['sha256']:
        raise ValueError('export/split hash mismatch')
    export_hashes = json.loads(
        (export_dir / 'source_hashes.json').read_text(encoding='utf-8'))
    if export_hashes.get('before') != export_hashes.get('after'):
        raise ValueError('seed1024 export source hash changed during export')

    frame_ids = export['frame_id'].astype(str)
    train_frames = np.isin(frame_ids, split['explore_train'])
    calibration_frames_mask = np.isin(frame_ids, split['calibration'])
    train_mask = train_frames[:, None] & export['valid']
    calibration_mask = calibration_frames_mask[:, None] & export['valid']
    x_train = export['features'][train_mask]
    y_train = export['route_label'][train_mask].astype(np.int64)
    if set(np.unique(y_train)) != {0, 1}:
        raise ValueError('seed1024 train policy labels must contain both classes')
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train)
    logistic = LogisticRegression(
        penalty='l2', C=1.0, class_weight=None, solver='lbfgs', max_iter=2000)
    logistic.fit(x_scaled, y_train)
    safe_features = policy_features(export['features'], export['valid'])
    logistic_scores = logistic_probability(
        safe_features.reshape(-1, len(FEATURE_NAMES)),
        scaler.mean_, scaler.scale_, logistic.coef_[0], logistic.intercept_[0],
    ).reshape(export['valid'].shape)
    sklearn_scores = logistic.predict_proba(
        scaler.transform(export['features'][calibration_mask]))[:, 1]
    if not np.allclose(logistic_scores[calibration_mask], sklearn_scores, atol=1e-10):
        raise ValueError('serialized Logistic probability reconstruction mismatch')

    from pcdet.utils import common_utils
    logger = common_utils.create_logger(output_dir / 'run.log', rank=0)
    dataset, post_cfg, info_position = build_eval_context(args.cfg_file, logger)
    calibration_frames = split['calibration']
    all_f = np.zeros_like(export['valid'], dtype=bool)
    oracle = export['route_label'].astype(bool) & export['valid']
    _, baseline_result, _ = evaluate_route(
        dataset, post_cfg, info_position, export, calibration_frames, all_f)
    _, saved_original_result = evaluate_saved_original(
        dataset, info_position,
        load_original_annotations(export_dir / 'original_annotations.pkl'),
        calibration_frames,
    )
    ff_equivalence = validate_equivalence(saved_original_result, baseline_result)
    _, oracle_result, _ = evaluate_route(
        dataset, post_cfg, info_position, export, calibration_frames, oracle)
    baseline_row = extract_detection_row(baseline_result)
    oracle_row = extract_detection_row(oracle_result)
    dxy = safe_features[..., FEATURE_NAMES.index('dxy')]
    best_dxy, dxy_rows = calibrate(
        'dxy', dxy, ('ge', 'le'), export, calibration_frames, calibration_mask,
        dataset, post_cfg, info_position, baseline_row)
    best_logistic, logistic_rows = calibrate(
        'logistic', logistic_scores, ('ge',), export, calibration_frames,
        calibration_mask, dataset, post_cfg, info_position, baseline_row)

    policy = {
        'status': 'frozen',
        'trained_seed': 1024,
        'split_sha256': split['sha256'],
        'feature_names': list(FEATURE_NAMES),
        'export_source_hashes': export_hashes['before'],
        'scaler': {
            'mean': scaler.mean_.tolist(),
            'scale': scaler.scale_.tolist(),
        },
        'logistic': {
            'coefficient': logistic.coef_[0].tolist(),
            'intercept': float(logistic.intercept_[0]),
            'direction': best_logistic['direction'],
            'threshold': encode_threshold(best_logistic['threshold']),
        },
        'dxy': {
            'direction': best_dxy['direction'],
            'threshold': encode_threshold(best_dxy['threshold']),
        },
        'calibration': {
            'f_f': baseline_row,
            'xy_oracle': oracle_row,
            'dxy_best': {
                key: encode_threshold(value) if key == 'threshold' else value
                for key, value in best_dxy.items()
            },
            'logistic_best': {
                key: encode_threshold(value) if key == 'threshold' else value
                for key, value in best_logistic.items()
            },
        },
    }
    write_json(output_dir / 'frozen_policy.json', policy)
    write_json(
        output_dir / 'train_statistics.json',
        train_statistics(export, train_mask),
    )
    rows = dxy_rows + logistic_rows
    with (output_dir / 'calibration_search.csv').open(
        'w', newline='', encoding='utf-8-sig'
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output_dir / 'summary.json', {
        'status': 'complete',
        'trained_seed': 1024,
        'split_sha256': split['sha256'],
        'dxy_best': policy['dxy'],
        'logistic_best': policy['logistic'],
        'calibration_f_f': baseline_row,
        'calibration_xy_oracle': oracle_row,
        'offline_f_f_equivalence_abs': ff_equivalence,
    })


if __name__ == '__main__':
    main()
