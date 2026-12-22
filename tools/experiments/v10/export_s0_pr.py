"""Export native Car Moderate 3D PR at epoch 60 and exactly decompose R40 slots."""

import argparse
import copy
import csv
import json
from pathlib import Path
from types import FunctionType

import numpy as np

from .diagnose_s0_predictions import load_inputs, PAIRS
from .export_g1a import digest, write_json

AP_KEY = 'Car_3d/moderate_R40'
AP_ATOL = 1e-6  # Absolute percentage points, not relative tolerance.


def capture_native_pr(official, gt, dt):
    """Run unchanged eval_class code with private, read-only observation wrappers.

    Only one class/difficulty/IoU combination is requested, so each threshold list
    and accumulated PR table is unambiguous. Original module globals are untouched.
    """
    captured = dict(selection_tp=0, selection_fn=0)
    namespace = dict(official.eval_class.__globals__)

    def statistics(*args, **kwargs):
        result = official.compute_statistics_jit(*args, **kwargs)
        if kwargs.get('compute_fp', False):
            raise AssertionError('expected only native score-selection calls here')
        captured['selection_tp'] += int(result[0])
        captured['selection_fn'] += int(result[2])
        return result

    def thresholds(scores, num_gt, *args, **kwargs):
        if 'thresholds' in captured:
            raise AssertionError('expected a single class/difficulty/IoU combination')
        captured['selection_tp_scores'] = np.asarray(scores).copy()
        captured['num_valid_gt'] = int(num_gt)
        selected = official.get_thresholds(scores, num_gt, *args, **kwargs)
        captured['thresholds'] = np.asarray(selected).copy()
        return selected

    def fused(*args, **kwargs):
        result = official.fused_compute_statistics(*args, **kwargs)
        captured['pr_counts'] = args[1].copy()  # Last call contains all parts.
        return result

    namespace.update(compute_statistics_jit=statistics, get_thresholds=thresholds,
                     fused_compute_statistics=fused)
    function = official.eval_class
    observed = FunctionType(function.__code__, namespace, function.__name__,
                            function.__defaults__, function.__closure__)
    observed.__kwdefaults__ = copy.copy(function.__kwdefaults__)
    native = observed(gt, dt, [0], [1], 2, np.full((1, 3, 1), .7), compute_aos=False)
    precision = np.asarray(native['precision'][0, 0, 0])
    recall = np.asarray(native['recall'][0, 0, 0])
    if precision.shape != (41,) or recall.shape != (41,) or not np.isfinite(precision).all() or not np.isfinite(recall).all():
        raise ValueError('unexpected native PR array shape or nonfinite values')
    count = len(captured['thresholds'])
    if not 0 <= count <= 41 or captured['selection_tp'] != len(captured['selection_tp_scores']):
        raise AssertionError('native threshold/TP accounting differs')
    counts = captured['pr_counts'][:, :3]
    if counts.shape != (count, 3) or not np.isfinite(counts).all():
        raise AssertionError('native PR count table differs')
    raw = np.zeros(41)
    if count:
        raw[:count] = counts[:, 0] / (counts[:, 0]+counts[:, 1])
        actual = counts[:, 0] / (counts[:, 0]+counts[:, 2])
        if not np.allclose(actual, recall[:count], rtol=0., atol=1e-12):
            raise AssertionError('captured counts do not reproduce native recall')
    envelope = np.maximum.accumulate(raw[::-1])[::-1]
    if not np.allclose(envelope, precision, rtol=0., atol=1e-12):
        raise AssertionError('captured counts do not reproduce native precision envelope')
    ap = float(np.asarray(official.get_mAP_R40(native['precision'])).reshape(-1)[0])
    if not np.isclose(ap, precision[1:].sum()*2.5, rtol=0., atol=1e-10):
        raise AssertionError('native R40 does not equal its 40 slot contributions')
    slots = []
    for i in range(41):
        active = i < count
        slots.append(dict(slot=i, nominal_grid_label=i/40., active=active,
                          threshold=float(captured['thresholds'][i]) if active else None,
                          actual_recall=float(recall[i]) if active else None,
                          raw_precision=float(raw[i]) if active else None,
                          interpolated_precision=float(precision[i]),
                          tp=int(counts[i, 0]) if active else None,
                          fp=int(counts[i, 1]) if active else None,
                          fn=int(counts[i, 2]) if active else None,
                          ap_contribution_pp=float(precision[i]*2.5) if i else 0.))
    return dict(ap_r40=ap, num_valid_gt=captured['num_valid_gt'],
                threshold_count=count, active_r40_slots=max(count-1, 0),
                selection_tp=captured['selection_tp'], selection_fn=captured['selection_fn'],
                selection_tp_scores=captured['selection_tp_scores'].tolist(),
                thresholds=captured['thresholds'].tolist(),
                precision_41=precision.tolist(), actual_recall_41=recall.tolist(), slots=slots)


def decompose(target, reference):
    """Exact algebraic partition of the reported R40 delta, not a causal effect."""
    contributions = dict(shared_slots_delta_pp=0., target_only_slots_pp=0., reference_only_slots_pp=0.)
    rows = []
    for a, b in zip(target['slots'][1:], reference['slots'][1:]):
        delta = a['ap_contribution_pp']-b['ap_contribution_pp']
        if a['active'] and b['active']:
            group = 'shared_slots_delta_pp'
        elif a['active']:
            group = 'target_only_slots_pp'
        elif b['active']:
            group = 'reference_only_slots_pp'
        else:
            group = 'both_inactive'
        if group != 'both_inactive':
            contributions[group] += delta
        rows.append(dict(slot=a['slot'], category=group, delta_ap_pp=delta,
                         target_actual_recall=a['actual_recall'], reference_actual_recall=b['actual_recall'],
                         target_threshold=a['threshold'], reference_threshold=b['threshold']))
    delta = target['ap_r40']-reference['ap_r40']
    if not np.isclose(sum(contributions.values()), delta, rtol=0., atol=1e-10):
        raise AssertionError('AP decomposition does not sum to the original delta')
    return dict(delta_ap_pp=delta, **contributions, slots=rows)


def report(result):
    lines = ['# Native S0 PR / R40 audit', '', 'Status: '+result['status'], '',
             'Car Moderate 3D, IoU=0.7, fixed epoch 60; no model inference.', '',
             '| Model | Saved AP | Recomputed AP | Selection TP | Valid GT | Threshold count | Active R40 slots |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for v, row in sorted(result['models'].items()):
        lines.append('| {} | {:.8f} | {:.8f} | {} | {} | {} | {} |'.format(
            v, row['saved_ap'], row['ap_r40'], row['selection_tp'], row['num_valid_gt'],
            row['threshold_count'], row['active_r40_slots']))
    if result['status'] == 'COMPLETE':
        lines += ['', '| Contrast | AP delta | Shared slots | Target-only slots | Reference-only slots |',
                  '|---|---:|---:|---:|---:|']
        for label, row in result['contrasts'].items():
            lines.append('| {} | {:+.8f} | {:+.8f} | {:+.8f} | {:+.8f} |'.format(label,
                row['delta_ap_pp'], row['shared_slots_delta_pp'], row['target_only_slots_pp'], row['reference_only_slots_pp']))
    lines += ['', '## Limits', ''] + ['- '+item for item in result['limitations']]
    return '\n'.join(lines)+'\n'


def plot_curves(output, models):
    try:
        import matplotlib
    except ImportError:
        print('matplotlib unavailable; exact curves remain in JSON/CSV', flush=True)
        return
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for v, model in sorted(models.items()):
        valid = [s for s in model['slots'] if s['active']]
        axes[0].plot([s['actual_recall'] for s in valid], [s['interpolated_precision'] for s in valid], marker='.', label=v)
        axes[1].plot(range(1, 41), [s['ap_contribution_pp'] for s in model['slots'][1:]], marker='.', label=v)
    axes[0].set_xlabel('Native measured recall (not slot label)')
    axes[0].set_ylabel('Native interpolated precision')
    axes[1].set_xlabel('R40 slot index')
    axes[1].set_ylabel('AP contribution (percentage points)')
    for axis in axes:
        axis.grid(alpha=.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(str(output/'native_pr.png'), dpi=180)
    plt.close(figure)


def run(args):
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('use a fresh output directory')
    infos, predictions, protocol, provenance = load_inputs(args.runs, args.data_root)
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as official
    gt = [info['annos'] for info in infos]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir/'protocol.json', dict(epoch=60, class_name='Car', difficulty='moderate',
        metric='3d', iou_threshold=.7, inputs=provenance,
        validation_info_sha256=protocol['validation_info_sha256'], frames=len(infos),
        source_sha256={str(Path(__file__)): digest(Path(__file__)),
                       str(Path(official.__file__)): digest(Path(official.__file__))},
        ap_absolute_tolerance_pp=AP_ATOL, training_or_inference_run=False))
    result = dict(status='RUNNING', models={}, contrasts={}, limitations=[
        'Native eval_class and kernels are unchanged; private wrappers only copy their intermediate values.',
        'Slot 0 is excluded from R40. Inactive slots remain zero exactly as in native evaluation.',
        'Slot index/40 is only a nominal grid label; actual recalls and score thresholds differ between models.',
        'The shared/one-sided slot decomposition is an algebraic identity, not a causal allocation: the native precision envelope can depend on later slots.',
        'A one-sided slot term does not mean a metric bug or justify changing the official metric. AP remains the frozen primary result.',
        'Only saved post-filter/post-NMS boxes are available. A PR sweep cannot recover deleted candidates.',
        'Single seed; no statistical significance or checkpoint/score-threshold selection.'])
    try:
        for v in 'ABCD':
            print(v+': native Moderate 3D evaluation / PR capture', flush=True)
            model = capture_native_pr(official, gt, predictions[v])
            folder = Path(provenance[v]['run_dir'])
            saved = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
            model['saved_ap'] = float(saved['final_metrics']['overall'][AP_KEY])
            model['ap_difference_pp'] = model['ap_r40']-model['saved_ap']
            model['ap_matches_saved'] = bool(np.isclose(model['ap_r40'], model['saved_ap'], rtol=0., atol=AP_ATOL))
            result['models'][v] = model
            write_json(args.output_dir/(v+'_pr.json'), model)
            with (args.output_dir/(v+'_pr.csv')).open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(model['slots'][0]))
                writer.writeheader()
                writer.writerows(model['slots'])
            print('{} AP={:.8f}, saved={:.8f}, thresholds={}'.format(v, model['ap_r40'], model['saved_ap'], model['threshold_count']), flush=True)
        if not all(m['ap_matches_saved'] for m in result['models'].values()):
            raise ValueError('native AP differs from saved results; review *_pr.json before interpreting any decomposition')
        if len({m['num_valid_gt'] for m in result['models'].values()}) != 1:
            raise ValueError('valid GT counts differ')
        result['contrasts'] = {a+'-'+b: decompose(result['models'][a], result['models'][b]) for a, b in PAIRS}
        result['status'] = 'COMPLETE'
    except Exception as error:
        result.update(status='FAIL', error_type=type(error).__name__, error=str(error))
        write_json(args.output_dir/'summary.json', result)
        (args.output_dir/'report.md').write_text(report(result), encoding='utf-8')
        raise
    write_json(args.output_dir/'summary.json', result)
    (args.output_dir/'report.md').write_text(report(result), encoding='utf-8')
    plot_curves(args.output_dir, result['models'])
    print('COMPLETE: '+str(args.output_dir/'report.md'), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs=4, type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
