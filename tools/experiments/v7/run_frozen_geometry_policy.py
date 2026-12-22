"""V7-P2 frozen geometry-policy value test with real KITTI AP routing.

Fit on one seed's unique matched training objects, choose a conservative
routing budget on that seed's calibration frames, freeze it, then apply the
policy to every valid proposal on held-out frames from both seeds.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .export_all_proposal_geometry import FEATURE_NAMES, sha256_file


ABLATIONS = {
    'm1_counts': (
        'log1p_virtual_count', 'log1p_lidar_count'),
    'm2_nonroad_geometry': (
        'log1p_virtual_count', 'log1p_lidar_count',
        'virtual_lidar_centroid_xy_gap_m'),
    'm3_plus_road_support': (
        'log1p_virtual_count', 'log1p_lidar_count',
        'virtual_lidar_centroid_xy_gap_m',
        'log1p_road_local_point_count',
        'road_nearest_point_xy_distance_m'),
    'm4_plus_road_height': FEATURE_NAMES,
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_export(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def load_sidecar(path, proposal_path, export):
    summary_path = path.parent / 'summary.json'
    summary = read_json(summary_path)
    if summary.get('status') != 'complete':
        raise ValueError(f'incomplete geometry sidecar: {summary_path}')
    if summary.get('scope') != 'all_valid_inference_proposals_label_blind':
        raise ValueError('geometry sidecar is not the label-blind all-proposal export')
    expected_hash = sha256_file(proposal_path)
    if summary.get('proposal_npz_sha256') != expected_hash:
        raise ValueError('geometry sidecar belongs to another proposal export')
    with np.load(path, allow_pickle=False) as data:
        required = ('frame_id', 'valid', 'processed_frame', 'features',
                    'feature_names', 'proposal_npz_sha256')
        missing = [name for name in required if name not in data.files]
        if missing:
            raise KeyError(f'geometry sidecar misses: {missing}')
        sidecar = {name: data[name] for name in required}
    if tuple(sidecar['feature_names'].astype(str)) != FEATURE_NAMES:
        raise ValueError('geometry feature schema mismatch')
    if not np.array_equal(sidecar['frame_id'].astype(str), export['frame_id'].astype(str)):
        raise ValueError('geometry/proposal frame order mismatch')
    if not np.array_equal(sidecar['valid'], export['valid']):
        raise ValueError('geometry/proposal validity mismatch')
    if not bool(np.all(sidecar['processed_frame'])):
        raise ValueError('geometry sidecar does not cover every frame')
    if sidecar['features'].shape != export['valid'].shape + (len(FEATURE_NAMES),):
        raise ValueError('geometry feature tensor shape mismatch')
    return sidecar


def load_seed_bundle(export_dir, geometry_dir):
    export_dir = Path(export_dir)
    proposal_path = export_dir / 'proposals.npz'
    export = load_export(proposal_path)
    sidecar = load_sidecar(
        Path(geometry_dir) / 'all_proposal_geometry.npz',
        proposal_path, export)
    return {
        'export_dir': export_dir,
        'export': export,
        'features': sidecar['features'].astype(np.float64),
        'seed': int(export['seed']),
    }


def unique_gt_training_mask(export, frame_ids, gain_threshold):
    frame_set = set(str(value) for value in frame_ids)
    mask = np.zeros_like(export['valid'], dtype=bool)
    for frame_index, frame_id in enumerate(export['frame_id'].astype(str)):
        if frame_id not in frame_set:
            continue
        groups = {}
        matched = export['valid'][frame_index] & export['matched'][frame_index]
        for proposal_index in np.flatnonzero(matched):
            gt_index = int(export['gt_index'][frame_index, proposal_index])
            old = groups.get(gt_index)
            if (old is None or export['scores_f_inference'][frame_index, proposal_index]
                    > export['scores_f_inference'][frame_index, old]):
                groups[gt_index] = int(proposal_index)
        for proposal_index in groups.values():
            gain = float(export['gain'][frame_index, proposal_index])
            if gain > gain_threshold or gain < -gain_threshold:
                mask[frame_index, proposal_index] = True
    return mask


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
    return (np.where(np.isfinite(matrix), matrix, median) - mean) / scale


def fit_models(bundle, train_frames, gain_threshold):
    from sklearn.linear_model import LogisticRegression

    export, all_features = bundle['export'], bundle['features']
    train_mask = unique_gt_training_mask(export, train_frames, gain_threshold)
    gain = export['gain'][train_mask]
    labels = (gain > gain_threshold).astype(np.int64)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError('training labels need both harmed and beneficial classes')
    name_to_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
    models = {}
    for model_name, feature_names in ABLATIONS.items():
        indices = [name_to_index[name] for name in feature_names]
        matrix = all_features[..., indices]
        train_x = matrix[train_mask]
        median, mean, scale = fit_preprocessor(train_x)
        model = LogisticRegression(
            C=1.0, class_weight='balanced', solver='liblinear',
            max_iter=2000, random_state=20260917)
        model.fit(transform(train_x, median, mean, scale), labels)
        flat = matrix.reshape(-1, len(indices))
        scores = model.predict_proba(
            transform(flat, median, mean, scale))[:, 1].reshape(
                export['valid'].shape)
        models[model_name] = {
            'feature_names': list(feature_names),
            'feature_indices': indices,
            'median': median.tolist(),
            'mean': mean.tolist(),
            'scale': scale.tolist(),
            'coefficient': model.coef_[0].tolist(),
            'intercept': float(model.intercept_[0]),
            'train_count': int(len(labels)),
            'train_harmed_count': int(labels.sum()),
            'scores': scores,
        }
    return models


def probability(features, model):
    indices = model['feature_indices']
    matrix = features[..., indices]
    median = np.asarray(model['median'])
    mean = np.asarray(model['mean'])
    scale = np.asarray(model['scale'])
    coefficient = np.asarray(model['coefficient'])
    logits = transform(matrix, median, mean, scale) @ coefficient + model['intercept']
    positive = logits >= 0
    result = np.empty_like(logits, dtype=np.float64)
    result[positive] = 1 / (1 + np.exp(-logits[positive]))
    exp_value = np.exp(logits[~positive])
    result[~positive] = exp_value / (1 + exp_value)
    return result


def threshold_for_rate(scores, mask, rate):
    values = scores[mask]
    if not len(values):
        raise ValueError('cannot calibrate routing rate on an empty proposal set')
    return float(np.percentile(values, 100 * (1 - rate)))


def route_from_threshold(scores, valid, threshold):
    return valid & np.isfinite(scores) & (scores >= threshold)


def route_diagnostics(export, frame_ids, route, gain_threshold):
    frame_mask = np.isin(export['frame_id'].astype(str), np.asarray(frame_ids).astype(str))
    valid = frame_mask[:, None] & export['valid']
    matched = valid & export['matched']
    harmed = matched & (export['gain'] > gain_threshold)
    beneficial = matched & (export['gain'] < -gain_threshold)
    return {
        'valid_proposal_count': int(valid.sum()),
        'routed_count': int((route & valid).sum()),
        'routing_rate': float((route & valid).sum() / valid.sum()),
        'routed_unmatched_count': int((route & valid & ~export['matched']).sum()),
        'harmed_count': int(harmed.sum()),
        'harmed_routed_count': int((route & harmed).sum()),
        'harmed_recovery_rate': (float((route & harmed).sum() / harmed.sum())
                                 if harmed.any() else None),
        'beneficial_count': int(beneficial.sum()),
        'beneficial_routed_count': int((route & beneficial).sum()),
        'beneficial_damage_rate': (float((route & beneficial).sum() / beneficial.sum())
                                   if beneficial.any() else None),
        'selected_positive_gain_sum': float(
            export['gain'][route & harmed].sum()),
        'selected_negative_gain_sum': float(
            export['gain'][route & beneficial].sum()),
    }


def evaluate_baseline(dataset, post, positions, bundle, frames):
    from tools.experiments.v6.v6_quick_oracle import (
        extract_detection_row, validate_equivalence)
    from tools.experiments.v6.v6_xy_route_eval import (
        evaluate_route, evaluate_saved_original, load_original_annotations)

    export = bundle['export']
    no_route = np.zeros_like(export['valid'], dtype=bool)
    _, result, _ = evaluate_route(
        dataset, post, positions, export, frames, no_route)
    _, saved = evaluate_saved_original(
        dataset, positions,
        load_original_annotations(bundle['export_dir'] / 'original_annotations.pkl'),
        frames)
    equivalence = validate_equivalence(saved, result)
    return extract_detection_row(result), equivalence


def calibrate_policy(dataset, post, positions, bundle, models, frames,
                     rates, gain_threshold):
    from tools.experiments.v6.v6_quick_oracle import extract_detection_row
    from tools.experiments.v6.v6_xy_route_eval import evaluate_route

    export = bundle['export']
    frame_mask = np.isin(export['frame_id'].astype(str), np.asarray(frames).astype(str))
    valid = frame_mask[:, None] & export['valid']
    baseline, equivalence = evaluate_baseline(
        dataset, post, positions, bundle, frames)
    rows, frozen = [], {}
    for model_name, model in models.items():
        candidates = []
        for rate in rates:
            threshold = threshold_for_rate(model['scores'], valid, rate)
            route = route_from_threshold(model['scores'], export['valid'], threshold)
            _, result, _ = evaluate_route(
                dataset, post, positions, export, frames, route)
            metric = extract_detection_row(result)
            diagnostics = route_diagnostics(
                export, frames, route, gain_threshold)
            row = {
                'model': model_name,
                'requested_routing_rate': rate,
                'threshold': threshold,
                'delta_3d_moderate': metric['3d_moderate'] - baseline['3d_moderate'],
                **metric,
                **diagnostics,
            }
            rows.append(row)
            candidates.append(row)
        best = max(candidates, key=lambda item: (
            item['3d_moderate'], -item['requested_routing_rate']))
        frozen[model_name] = {
            key: value for key, value in model.items() if key != 'scores'
        }
        frozen[model_name].update({
            'threshold': best['threshold'],
            'calibrated_routing_rate': best['routing_rate'],
            'calibration_delta_3d_moderate': best['delta_3d_moderate'],
        })
    return baseline, equivalence, rows, frozen


def evaluate_frozen(dataset, post, positions, bundle, policy, frames,
                    gain_threshold):
    from tools.experiments.v6.v6_quick_oracle import extract_detection_row
    from tools.experiments.v6.v6_xy_route_eval import evaluate_route

    baseline, equivalence = evaluate_baseline(
        dataset, post, positions, bundle, frames)
    results = {}
    for model_name, model in policy.items():
        scores = probability(bundle['features'], model)
        route = route_from_threshold(
            scores, bundle['export']['valid'], model['threshold'])
        text, result, _ = evaluate_route(
            dataset, post, positions, bundle['export'], frames, route)
        metric = extract_detection_row(result)
        results[model_name] = {
            **metric,
            'delta_3d_moderate': metric['3d_moderate'] - baseline['3d_moderate'],
            'result_text': text,
            **route_diagnostics(
                bundle['export'], frames, route, gain_threshold),
        }
    return baseline, equivalence, results


def write_report(summary, path):
    lines = [
        '# V7-P2 frozen geometry policy value test', '',
        f"Gain-label threshold: {summary['gain_threshold']}", '',
        '| Train seed | Test seed | Model | Calibration ΔAP | Held-out ΔAP | Route rate | Harm recovery | Beneficial damage |',
        '|---:|---:|---|---:|---:|---:|---:|---:|',
    ]
    for direction in summary['directions']:
        source, target = direction['train_seed'], direction['test_seed']
        for model_name, result in direction['heldout']['models'].items():
            model = direction['policy'][model_name]
            lines.append(
                f"| {source} | {target} | {model_name} | "
                f"{model['calibration_delta_3d_moderate']:+.4f} | "
                f"{result['delta_3d_moderate']:+.4f} | "
                f"{100 * result['routing_rate']:.2f}% | "
                f"{100 * result['harmed_recovery_rate']:.2f}% | "
                f"{100 * result['beneficial_damage_rate']:.2f}% |")
    lines.extend([
        '',
        'All routing decisions are computed for every valid proposal without GT selection.',
        'Routing changes XY only; all other box parameters and Fusion scores remain fixed.',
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
                        default=[0.01, 0.03, 0.05, 0.10, 0.15])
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
    from tools.experiments.v6.v6_xy_predictability import verify_frame_split
    verify_frame_split(split)
    for bundle in bundles.values():
        if str(bundle['export']['split_sha256']) != split['sha256']:
            raise ValueError('proposal export/split mismatch')

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    from pcdet.utils import common_utils
    logger = common_utils.create_logger(output_dir / 'run.log', rank=0)
    from tools.experiments.v6.v6_xy_route_eval import build_eval_context
    dataset, post, positions = build_eval_context(args.cfg_file, logger)

    summary = {
        'status': 'complete',
        'gain_threshold': args.gain_threshold,
        'routing_rates': args.routing_rates,
        'split_sha256': split['sha256'],
        'directions': [],
    }
    names = list(bundles)
    calibration_rows = []
    for source_name, target_name in ((names[0], names[1]), (names[1], names[0])):
        source, target = bundles[source_name], bundles[target_name]
        models = fit_models(source, split['explore_train'], args.gain_threshold)
        calibration_baseline, calibration_equivalence, rows, policy = calibrate_policy(
            dataset, post, positions, source, models, split['calibration'],
            sorted(set(args.routing_rates)), args.gain_threshold)
        calibration_rows.extend([
            {'train_seed': source['seed'], **row} for row in rows])
        heldout_baseline, heldout_equivalence, heldout_models = evaluate_frozen(
            dataset, post, positions, target, policy, split['held_out'],
            args.gain_threshold)
        direction = {
            'train_name': source_name,
            'train_seed': source['seed'],
            'test_name': target_name,
            'test_seed': target['seed'],
            'calibration': {
                'baseline': calibration_baseline,
                'offline_equivalence_abs': calibration_equivalence,
            },
            'policy': policy,
            'heldout': {
                'baseline': heldout_baseline,
                'offline_equivalence_abs': heldout_equivalence,
                'models': heldout_models,
            },
        }
        summary['directions'].append(direction)
        for model_name, result in heldout_models.items():
            (output_dir / f'{source_name}_to_{target_name}_{model_name}.txt').write_text(
                result.pop('result_text'), encoding='utf-8')

    with (output_dir / 'calibration_search.csv').open(
            'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(calibration_rows[0]))
        writer.writeheader()
        writer.writerows(calibration_rows)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, output_dir / 'report.md')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
