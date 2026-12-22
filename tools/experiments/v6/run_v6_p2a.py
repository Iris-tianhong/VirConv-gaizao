"""Diagnose P1, fit 11D Logistic, evaluate paired seeds, and summarize P2-A."""

import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np

from .run_v6_quick_oracle import sha256_file
from .v6_quick_oracle import extract_detection_row, validate_equivalence, write_json
from .v6_xy_predictability import (
    FEATURE_NAMES, candidate_thresholds, choose_calibration_candidate,
    inference_scores, route_mask, verify_frame_split,
)
from .v6_xy_route_eval import (
    load_export, build_eval_context, evaluate_route, evaluate_saved_original,
    load_original_annotations,
)
from .v6_evidence_support import P2_NAMES, decide_p2, features11


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def threshold_json(value):
    return 'inf' if np.isposinf(value) else '-inf' if np.isneginf(value) else float(value)


def pipeline_hashes():
    paths = (
        'tools/experiments/run_v6_p2a.py', 'tools/experiments/v6_evidence_support.py',
        'tools/experiments/v6_xy_route_eval.py', 'tools/experiments/v6_quick_oracle.py',
        'tools/experiments/v6_xy_predictability.py',
        'pcdet/datasets/kitti/kitti_dataset.py',
        'pcdet/datasets/kitti/kitti_dataset_mm.py',
        'pcdet/datasets/kitti/kitti_object_eval_python/eval.py',
        'pcdet/models/model_utils/model_nms_utils.py',
    )
    return {p: sha256_file(p) for p in paths}


def load_paired(args):
    root = Path(args.p1_export_dir)
    export = load_export(root / 'proposals.npz')
    sidecar = load_export(Path(args.support_dir) / 'support.npz')
    status = read_json(Path(args.support_dir) / 'summary.json')
    split = read_json(args.split_file)
    verify_frame_split(split)
    if status.get('status') != 'complete' or status.get('scope') != 'full_export':
        raise ValueError('fit/evaluate requires complete full support export')
    if status.get('support_npz_sha256') != sha256_file(Path(args.support_dir) / 'support.npz'):
        raise ValueError('support artifact hash mismatch')
    if str(export['split_sha256']) != split['sha256']:
        raise ValueError('split mismatch')
    expected_frames = set(split['explore_train'] + split['calibration'] + split['held_out'])
    if len(export['frame_id']) != 3769 or set(export['frame_id'].astype(str)) != expected_frames:
        raise ValueError('P1 export must contain exactly the split frames')
    if tuple(export['feature_names']) != FEATURE_NAMES:
        raise ValueError('P1 feature names mismatch')
    digest = sha256_file(root / 'proposals.npz')
    if str(sidecar['p1_npz_sha256']) != digest or status['p1_npz_sha256'] != digest:
        raise ValueError('support does not belong to this P1 NPZ')
    hashes = read_json(root / 'source_hashes.json')
    if hashes['before'] != hashes['after'] or hashes['before'] != status['p1_source_hashes']:
        raise ValueError('P1/support source hashes mismatch')
    if hashes['before'].get(Path(args.cfg_file).as_posix()) != sha256_file(args.cfg_file):
        raise ValueError('evaluator config differs from exported config')
    x = features11(export, sidecar)
    return export, x, split, status


def probability(x, config):
    n = len(config['feature_names'])
    mean = np.asarray(config['mean'])
    scale = np.asarray(config['scale'])
    coef = np.asarray(config['coefficient'])
    if mean.shape != (n,) or scale.shape != (n,) or coef.shape != (n,) or np.any(scale <= 0):
        raise ValueError('invalid scaler/model shape')
    logits = ((x[..., :n] - mean) / scale) @ coef + float(config['intercept'])
    return inference_scores(logits.reshape(-1), False).reshape(x.shape[:-1])


def make_route(scores, valid, threshold):
    return route_mask(scores.reshape(-1), valid.reshape(-1), 'ge', float(threshold)).reshape(valid.shape)


def summarize_metrics(export, frame_mask, scores, route):
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, precision_score, recall_score
    valid = frame_mask[:, None] & export['valid']
    matched = valid & export['matched']
    y = export['route_label'][matched]
    prediction = route[matched]
    gain = export['gain'][matched]
    two_classes = len(np.unique(y)) == 2
    chosen = gain[prediction]
    return {
        'matched_count': int(matched.sum()),
        'positive_rate_matched': float(y.mean()) if len(y) else None,
        'auprc_matched': float(average_precision_score(y, scores[matched])) if two_classes else None,
        'balanced_accuracy_matched': float(balanced_accuracy_score(y, prediction)) if two_classes else None,
        'precision_matched': float(precision_score(y, prediction, zero_division=0)) if len(y) else None,
        'recall_matched': float(recall_score(y, prediction, zero_division=0)) if len(y) else None,
        'routing_rate': float((route & valid).sum() / valid.sum()),
        'routed_unmatched_count': int((route & valid & ~export['matched']).sum()),
        'selected_gain_sum': float(chosen[chosen > 0].sum()),
        'selected_loss_sum': float(-chosen[chosen < 0].sum()),
        'net_gain_per_matched': float(np.where(prediction, gain, 0).mean()) if len(gain) else None,
    }


def evaluate_bases(args, export, frames, out):
    from pcdet.utils import common_utils
    logger = common_utils.create_logger(out / 'run.log', rank=0)
    dataset, post, positions = build_eval_context(args.cfg_file, logger)
    all_f = np.zeros_like(export['valid'])
    logger.info('Checking offline F/F and XY Oracle on %d frames', len(frames))
    _, ff, _ = evaluate_route(dataset, post, positions, export, frames, all_f)
    _, original = evaluate_saved_original(dataset, positions, load_original_annotations(
        Path(args.p1_export_dir) / 'original_annotations.pkl'), frames)
    equivalence = validate_equivalence(original, ff)
    _, oracle, _ = evaluate_route(dataset, post, positions, export, frames,
                                  export['route_label'].astype(bool) & export['valid'])
    return dataset, post, positions, logger, extract_detection_row(ff), extract_detection_row(oracle), equivalence


def fit(args, out):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import sklearn

    export, x, split, support_status = load_paired(args)
    if int(export['seed']) != 1024:
        raise ValueError('fit only seed1024')
    old_policy_path = Path(args.p1_fit_dir) / 'frozen_policy.json'
    old = read_json(old_policy_path)
    if (old['status'] != 'frozen' or old['trained_seed'] != 1024
            or old['split_sha256'] != split['sha256']
            or old['feature_names'] != list(FEATURE_NAMES)
            or old['export_source_hashes'] != support_status['p1_source_hashes']):
        raise ValueError('invalid original P1 policy')
    p1 = {
        'feature_names': list(FEATURE_NAMES), **old['scaler'],
        'coefficient': old['logistic']['coefficient'],
        'intercept': old['logistic']['intercept'],
        'threshold': old['logistic']['threshold'],
    }
    train = np.isin(export['frame_id'], split['explore_train'])[:, None] & export['valid']
    cal_frame_mask = np.isin(export['frame_id'], split['calibration'])
    cal = cal_frame_mask[:, None] & export['valid']
    y = export['route_label'][train]
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('train needs both policy classes')
    models = {}
    for name, n in (('p1_reproduced', 8), ('p2a', 11)):
        scaler = StandardScaler().fit(x[train, :n])
        model = LogisticRegression(penalty='l2', C=1.0, class_weight=None, solver='lbfgs', max_iter=2000)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model.fit(scaler.transform(x[train, :n]), y)
        config = {
            'feature_names': list(P2_NAMES[:n]), 'mean': scaler.mean_.tolist(),
            'scale': scaler.scale_.tolist(), 'coefficient': model.coef_[0].tolist(),
            'intercept': float(model.intercept_[0]),
        }
        scores = probability(x, config)
        if not np.allclose(scores[cal], model.predict_proba(scaler.transform(x[cal, :n]))[:, 1], atol=1e-10, rtol=0):
            raise ValueError('serialized probability mismatch')
        models[name] = config
    for key in ('mean', 'scale', 'coefficient', 'intercept'):
        if not np.allclose(p1[key], models['p1_reproduced'][key], atol=1e-8, rtol=1e-7):
            raise ValueError(f'8D P1 refit differs in {key}; check export/software versions')
    p1_refit_error = float(np.max(np.abs(probability(x, p1) - probability(x, models['p1_reproduced']))))
    frames = split['calibration']
    dataset, post, positions, logger, ff, oracle, equivalence = evaluate_bases(args, export, frames, out)
    p1_scores = probability(x, p1)
    p1_route = make_route(p1_scores, export['valid'], p1['threshold'])
    _, p1_result, _ = evaluate_route(dataset, post, positions, export, frames, p1_route)
    p1_row = extract_detection_row(p1_result)
    for key in ff:
        if abs(ff[key] - old['calibration']['f_f'][key]) >= .001 or abs(p1_row[key] - old['calibration']['logistic_best'][key]) >= .001:
            raise ValueError('historical P1 calibration AP mismatch')
    p2 = models['p2a']
    scores = probability(x, p2)
    thresholds = candidate_thresholds(scores[cal])
    rows = []
    with (out / 'calibration_search.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = None
        for index, threshold in enumerate(thresholds):
            route = make_route(scores, export['valid'], threshold)
            _, result, _ = evaluate_route(dataset, post, positions, export, frames, route)
            metric = extract_detection_row(result)
            row = {'direction': 'ge', 'threshold': float(threshold),
                   'ap_3d_moderate': metric['3d_moderate'],
                   'routed_count': int((route & cal).sum()),
                   'bev_delta_abs': abs(metric['bev_moderate'] - ff['bev_moderate']), **metric}
            rows.append(row)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            logger.info('P2-A calibration %d/%d threshold=%s AP=%.5f routed=%d',
                        index + 1, len(thresholds), threshold, metric['3d_moderate'], row['routed_count'])
    best = choose_calibration_candidate(rows)
    p2['threshold'] = threshold_json(best['threshold'])
    policy = {
        'status': 'frozen', 'trained_seed': 1024, 'split_sha256': split['sha256'],
        'p1': p1, 'p2a': p2, 'p1_policy_sha256': sha256_file(old_policy_path),
        'p1_source_hashes': support_status['p1_source_hashes'],
        'support_source_hashes': support_status['support_source_hashes'],
        'pipeline_hashes': pipeline_hashes(), 'sklearn_version': sklearn.__version__,
    }
    write_json(out / 'frozen_policy.json', policy)
    write_json(out / 'summary.json', {
        'status': 'complete', 'split_sha256': split['sha256'],
        'offline_f_f_equivalence_abs': equivalence, 'p1_refit_max_probability_error': p1_refit_error,
        'calibration_f_f': ff, 'calibration_xy_oracle': oracle, 'calibration_p1': p1_row,
        'calibration_p2a': {k: threshold_json(v) if k == 'threshold' else v for k, v in best.items()},
        'classification_p1': summarize_metrics(export, cal_frame_mask, p1_scores, p1_route),
        'classification_p2a': summarize_metrics(export, cal_frame_mask, scores, make_route(scores, export['valid'], p2['threshold'])),
    })


def evaluate(args, out):
    export, x, split, support_status = load_paired(args)
    policy = read_json(args.policy_file)
    if policy['status'] != 'frozen' or policy['trained_seed'] != 1024 or policy['split_sha256'] != split['sha256']:
        raise ValueError('invalid frozen P2-A policy')
    if policy['pipeline_hashes'] != pipeline_hashes():
        raise ValueError('evaluation source changed since fitting')
    for key in ('p1_source_hashes', 'support_source_hashes'):
        if policy[key] != support_status[key]:
            raise ValueError(f'cross-seed source mismatch: {key}')
    history = read_json(Path(args.p1_heldout_dir) / 'summary.json')
    if (history['status'] != 'complete' or history['seed'] != int(export['seed'])
            or history['split_sha256'] != split['sha256'] or history['scene_count'] != 754):
        raise ValueError('invalid historical P1 held-out summary')
    frames = split['held_out']
    frame_mask = np.isin(export['frame_id'], frames)
    dataset, post, positions, logger, ff, oracle, equivalence = evaluate_bases(args, export, frames, out)
    result = {'status': 'complete', 'seed': int(export['seed']), 'scene_count': len(frames),
              'split_sha256': split['sha256'], 'policy_sha256': sha256_file(args.policy_file),
              'offline_f_f_equivalence_abs': equivalence, 'f_f': ff, 'xy_oracle': oracle,
              'scope': 'exploratory_reused_held_out', 'classification': {}}
    headroom = oracle['3d_moderate'] - ff['3d_moderate']
    for name in ('p1', 'p2a'):
        scores = probability(x, policy[name])
        route = make_route(scores, export['valid'], policy[name]['threshold'])
        text, metrics, _ = evaluate_route(dataset, post, positions, export, frames, route)
        (out / (name + '_result.txt')).write_text(text, encoding='utf-8')
        row = extract_detection_row(metrics)
        cls = summarize_metrics(export, frame_mask, scores, route)
        delta = row['3d_moderate'] - ff['3d_moderate']
        result[name] = {**row, 'delta_3d_moderate': delta,
                        'delta_3d_hard': row['3d_hard'] - ff['3d_hard'],
                        'delta_bev_moderate': row['bev_moderate'] - ff['bev_moderate'],
                        'recovery': delta / headroom if headroom > 0 else None,
                        'routing_rate': cls['routing_rate']}
        result['classification'][name] = cls
        logger.info('%s held-out AP=%.5f delta=%+.5f', name, row['3d_moderate'], delta)
    for key in ff:
        for new, old in ((ff, history['f_f']), (oracle, history['xy_oracle']), (result['p1'], history['logistic'])):
            if abs(new[key] - old[key]) >= .001:
                raise ValueError(f'historical P1 held-out AP mismatch: {key}')
    result['p2_minus_p1_3d_moderate'] = result['p2a']['3d_moderate'] - result['p1']['3d_moderate']
    write_json(out / 'summary.json', result)


def diagnose(args, out):
    root = Path(args.p1_fit_dir)
    policy = read_json(root / 'frozen_policy.json')
    cal = policy['calibration']
    result = {
        'status': 'complete', 'train_statistics': read_json(root / 'train_statistics.json'),
        'calibration': cal,
        'calibration_logistic_delta': cal['logistic_best']['3d_moderate'] - cal['f_f']['3d_moderate'],
        'held_out': [read_json(Path(path) / 'summary.json') for path in (args.held1024, args.held2048)],
        'interpretation': 'Calibration gain alone does not prove generalization; AUPRC must use its matched-positive base rate.',
    }
    write_json(out / 'diagnostics.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def summarize(args, out):
    rows = [read_json(Path(path) / 'summary.json') for path in (args.held1024, args.held2048)]
    if any(r['status'] != 'complete' or r['scene_count'] != 754 for r in rows):
        raise ValueError('incomplete paired held-out run')
    if len({r['split_sha256'] for r in rows}) != 1 or len({r['policy_sha256'] for r in rows}) != 1:
        raise ValueError('seeds used different split/policy')
    decision = decide_p2(rows)
    lines = ['# V6-P2-A paired exploratory results', '',
             '| Seed | Model | Route AP | Delta AP | Recovery | Route rate | Hard delta | BEV Mod delta |',
             '|---:|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        for name in ('p1', 'p2a'):
            r = row[name]
            recovery = 'n/a' if r['recovery'] is None else f"{100*r['recovery']:.2f}%"
            lines.append(f"| {row['seed']} | {name} | {r['3d_moderate']:.4f} | {r['delta_3d_moderate']:+.4f} | {recovery} | {100*r['routing_rate']:.2f}% | {r['delta_3d_hard']:+.4f} | {r['delta_bev_moderate']:+.4f} |")
    lines += ['', '| Seed | Model | Positive rate (matched) | AUPRC (matched) | Balanced acc | Precision | Recall |',
              '|---:|---|---:|---:|---:|---:|---:|']
    for row in rows:
        for name in ('p1', 'p2a'):
            r = row['classification'][name]
            values = [r[k] for k in ('positive_rate_matched', 'auprc_matched', 'balanced_accuracy_matched', 'precision_matched', 'recall_matched')]
            lines.append(f"| {row['seed']} | {name} | " + ' | '.join('n/a' if v is None else f'{v:.4f}' for v in values) + ' |')
    lines += ['', 'Decision: ' + decision['outcome'], '',
              'Incremental AP (P2-A minus P1): ' + ', '.join(f"seed {r['seed']}: {r['p2_minus_p1_3d_moderate']:+.4f}" for r in rows),
              '', 'The reused held-out frames are exploratory. These gates do not establish statistical significance or prove predictability/impossibility.']
    write_json(out / 'summary.json', {'status': 'complete', 'decision': decision, 'seeds': rows})
    (out / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('diagnose', 'fit', 'evaluate', 'summarize'):
        p = sub.add_parser(command)
        p.add_argument('--output_dir', required=True)
        if command in ('fit', 'evaluate'):
            p.add_argument('--p1_export_dir', required=True)
            p.add_argument('--support_dir', required=True)
            p.add_argument('--split_file', required=True)
            p.add_argument('--cfg_file', default='tools/cfgs/models/kitti/VirConv-T.yaml')
        if command in ('diagnose', 'fit'):
            p.add_argument('--p1_fit_dir', required=True)
        if command in ('diagnose', 'summarize'):
            p.add_argument('--held1024', required=True)
            p.add_argument('--held2048', required=True)
        if command == 'evaluate':
            p.add_argument('--policy_file', required=True)
            p.add_argument('--p1_heldout_dir', required=True)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    try:
        {'diagnose': diagnose, 'fit': fit, 'evaluate': evaluate, 'summarize': summarize}[args.command](args, out)
    except Exception as error:
        write_json(out / 'summary.json', {'status': 'invalid', 'reason': str(error)})
        raise


if __name__ == '__main__':
    main()
