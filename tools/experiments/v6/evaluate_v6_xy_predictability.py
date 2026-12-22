"""Evaluate one seed with the immutable seed1024 V6-P1 policy."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, precision_score, recall_score,
)

from .fit_v6_xy_predictability import encode_threshold
from .v6_quick_oracle import extract_detection_row, validate_equivalence, write_json
from .v6_xy_predictability import (
    FEATURE_NAMES, logistic_probability, policy_features, route_mask,
    verify_frame_split,
)
from .v6_xy_route_eval import (
    build_eval_context, evaluate_route, evaluate_saved_original, load_export,
    load_original_annotations,
)


def decode_threshold(value):
    if value == 'inf':
        return np.inf
    if value == '-inf':
        return -np.inf
    return float(value)


def classification_metrics(export, frame_mask, scores, route):
    matched = frame_mask[:, None] & export['matched'] & export['valid']
    labels = export['route_label'][matched].astype(np.int64)
    selected = route[matched].astype(np.int64)
    values = scores[matched]
    if len(np.unique(labels)) != 2:
        raise ValueError('held-out matched-positive labels do not contain both classes')
    return {
        'matched_count': int(len(labels)),
        'positive_rate': float(labels.mean()),
        'auprc_positive': float(average_precision_score(labels, values)),
        'balanced_accuracy': float(balanced_accuracy_score(labels, selected)),
        'precision': float(precision_score(labels, selected, zero_division=0)),
        'recall': float(recall_score(labels, selected, zero_division=0)),
    }


def detection_summary(results, routing_rate):
    f_row = extract_detection_row(results['f_f'])
    oracle_row = extract_detection_row(results['xy_oracle'])
    output = {}
    denominator = oracle_row['3d_moderate'] - f_row['3d_moderate']
    for name in ('dxy', 'logistic'):
        row = extract_detection_row(results[name])
        delta = row['3d_moderate'] - f_row['3d_moderate']
        output[name] = {
            **row,
            'delta_3d_moderate': delta,
            'delta_3d_hard': row['3d_hard'] - f_row['3d_hard'],
            'delta_bev_moderate': row['bev_moderate'] - f_row['bev_moderate'],
            'oracle_headroom_3d_moderate': denominator,
            'recovery': None if denominator <= 0 else delta / denominator,
            'routing_rate': routing_rate[name],
        }
    return f_row, oracle_row, output


def main():
    parser = argparse.ArgumentParser(description='Evaluate frozen V6-P1 held-out route')
    parser.add_argument('--export_dir', required=True)
    parser.add_argument('--policy_file', required=True)
    parser.add_argument('--split_file', required=True)
    parser.add_argument('--cfg_file', default='tools/cfgs/models/kitti/VirConv-T.yaml')
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    export_dir = Path(args.export_dir)
    export = load_export(export_dir / 'proposals.npz')
    if len(export['frame_id']) != 3769:
        raise ValueError('V6-P1 held-out evaluation requires a full 3769-frame export')
    policy = json.loads(Path(args.policy_file).read_text(encoding='utf-8'))
    split = json.loads(Path(args.split_file).read_text(encoding='utf-8'))
    verify_frame_split(split)
    if policy.get('status') != 'frozen' or policy.get('trained_seed') != 1024:
        raise ValueError('V6-P1 policy is not a frozen seed1024 policy')
    if policy.get('split_sha256') != split['sha256']:
        raise ValueError('policy/split hash mismatch')
    if str(export['split_sha256']) != split['sha256']:
        raise ValueError('export/split hash mismatch')
    if tuple(policy.get('feature_names', ())) != FEATURE_NAMES:
        raise ValueError('policy feature order mismatch')
    export_hashes = json.loads(
        (export_dir / 'source_hashes.json').read_text(encoding='utf-8'))
    if export_hashes.get('before') != export_hashes.get('after'):
        raise ValueError('export source hash changed during export')
    if export_hashes.get('before') != policy.get('export_source_hashes'):
        raise ValueError('seed export source/config/checkpoint hashes differ')

    features = policy_features(export['features'], export['valid'])
    logistic_cfg = policy['logistic']
    logistic_scores = logistic_probability(
        features.reshape(-1, len(FEATURE_NAMES)),
        policy['scaler']['mean'],
        policy['scaler']['scale'],
        logistic_cfg['coefficient'],
        logistic_cfg['intercept'],
    ).reshape(export['valid'].shape)
    dxy_scores = features[..., FEATURE_NAMES.index('dxy')]
    dxy_route = route_mask(
        dxy_scores.reshape(-1), export['valid'].reshape(-1),
        policy['dxy']['direction'], decode_threshold(policy['dxy']['threshold']),
    ).reshape(export['valid'].shape)
    logistic_route = route_mask(
        logistic_scores.reshape(-1), export['valid'].reshape(-1),
        logistic_cfg['direction'], decode_threshold(logistic_cfg['threshold']),
    ).reshape(export['valid'].shape)
    oracle_route = export['route_label'].astype(bool) & export['valid']
    all_f = np.zeros_like(export['valid'], dtype=bool)
    frame_ids = export['frame_id'].astype(str)
    held_mask = np.isin(frame_ids, split['held_out'])
    held_frames = split['held_out']
    valid_held = held_mask[:, None] & export['valid']
    routing_rate = {
        'dxy': float((dxy_route & valid_held).sum() / valid_held.sum()),
        'logistic': float((logistic_route & valid_held).sum() / valid_held.sum()),
    }

    from pcdet.utils import common_utils
    logger = common_utils.create_logger(output_dir / 'run.log', rank=0)
    dataset, post_cfg, info_position = build_eval_context(args.cfg_file, logger)
    routes = {
        'f_f': all_f,
        'xy_oracle': oracle_route,
        'dxy': dxy_route,
        'logistic': logistic_route,
    }
    results = {}
    result_strings = {}
    for name, route in routes.items():
        result_string, result_dict, _ = evaluate_route(
            dataset, post_cfg, info_position, export, held_frames, route)
        results[name] = result_dict
        result_strings[name] = result_string
        (output_dir / f'{name}_result.txt').write_text(result_string, encoding='utf-8')
    _, saved_original_result = evaluate_saved_original(
        dataset, info_position,
        load_original_annotations(export_dir / 'original_annotations.pkl'),
        held_frames,
    )
    ff_equivalence = validate_equivalence(saved_original_result, results['f_f'])
    f_row, oracle_row, route_detection = detection_summary(results, routing_rate)
    dxy_metric_scores = (
        dxy_scores if policy['dxy']['direction'] == 'ge' else -dxy_scores)
    classification = {
        'dxy': classification_metrics(
            export, held_mask, dxy_metric_scores, dxy_route),
        'logistic': classification_metrics(
            export, held_mask, logistic_scores, logistic_route),
    }
    summary = {
        'status': 'complete',
        'seed': int(export['seed']),
        'scene_count': len(held_frames),
        'split_sha256': split['sha256'],
        'f_f': f_row,
        'xy_oracle': oracle_row,
        'dxy': route_detection['dxy'],
        'logistic': route_detection['logistic'],
        'classification': classification,
        'offline_f_f_equivalence_abs': ff_equivalence,
        'policy_thresholds': {
            'dxy': {
                **policy['dxy'],
                'threshold': encode_threshold(
                    decode_threshold(policy['dxy']['threshold'])),
            },
            'logistic': {
                'direction': logistic_cfg['direction'],
                'threshold': encode_threshold(
                    decode_threshold(logistic_cfg['threshold'])),
            },
        },
    }
    write_json(output_dir / 'summary.json', summary)


if __name__ == '__main__':
    main()
