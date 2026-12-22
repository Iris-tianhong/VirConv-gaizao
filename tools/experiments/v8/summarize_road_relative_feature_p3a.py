"""Summarize frozen B0/B1/B2 KITTI AP, including distance slices."""

import argparse
import copy
import json
import pickle
from pathlib import Path

import numpy as np


SLICES = (
    ('all', 0.0, float('inf')),
    ('0-30m', 0.0, 30.0),
    ('30-45m', 30.0, 45.0),
    ('45m+', 45.0, float('inf')),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kitti_root', type=Path, required=True)
    parser.add_argument('--baseline_result', type=Path, required=True)
    parser.add_argument('--b1_result', type=Path, required=True)
    parser.add_argument('--b2_result', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--minimum_moderate_gain', type=float, default=0.10)
    return parser.parse_args()


def radial_mask(annotations, low, high, keep_dontcare=False):
    locations = np.asarray(annotations['location'])
    if locations.ndim != 2 or locations.shape[1] != 3:
        raise ValueError('KITTI annotations require Nx3 camera locations')
    distance = np.hypot(locations[:, 0], locations[:, 2])
    mask = (distance >= low) & (distance < high)
    if keep_dontcare:
        mask |= np.asarray(annotations['name']) == 'DontCare'
    return mask


def subset_annotations(annotations, low, high, keep_dontcare=False):
    mask = radial_mask(annotations, low, high, keep_dontcare=keep_dontcare)
    result = {}
    for key, value in annotations.items():
        array = np.asarray(value)
        result[key] = array[mask].copy() if array.ndim and len(array) == len(mask) else copy.deepcopy(value)
    return result


def frame_id(annotation):
    value = annotation.get('frame_id')
    if value is None:
        return None
    array = np.asarray(value).reshape(-1)
    return str(array[0]) if len(array) else None


def load_detections(path, expected_count):
    with path.open('rb') as stream:
        detections = pickle.load(stream)
    if len(detections) != expected_count:
        raise ValueError('%s has %d frames; expected %d' % (
            path, len(detections), expected_count))
    return detections


def find_metric(metrics, difficulty):
    exact = 'Car_3d/%s_R40' % difficulty
    if exact in metrics:
        return float(metrics[exact]), exact
    candidates = [key for key in metrics
                  if 'Car_3d' in key and difficulty in key.lower() and 'R40' in key]
    if len(candidates) != 1:
        raise KeyError('cannot uniquely resolve %s 3D R40 metric: %s' % (
            difficulty, candidates))
    return float(metrics[candidates[0]]), candidates[0]


def evaluate(gt_annos, detections, low, high):
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    gt = [subset_annotations(item, low, high, keep_dontcare=True) for item in gt_annos]
    det = [subset_annotations(item, low, high, keep_dontcare=False) for item in detections]
    result_string, metrics = kitti_eval.get_official_eval_result(gt, det, ['Car'])
    values, keys = {}, {}
    for difficulty in ('easy', 'moderate', 'hard'):
        values[difficulty], keys[difficulty] = find_metric(metrics, difficulty)
    return values, keys, result_string


def main():
    args = parse_args()
    info_path = args.kitti_root.resolve() / 'kitti_infos_val.pkl'
    with info_path.open('rb') as stream:
        infos = pickle.load(stream)
    gt_annos = [copy.deepcopy(info['annos']) for info in infos]
    paths = {
        'B0': args.baseline_result.resolve(),
        'B1_vp_only': args.b1_result.resolve(),
        'B2_all': args.b2_result.resolve(),
    }
    detections = {name: load_detections(path, len(infos)) for name, path in paths.items()}
    results, raw_reports, metric_keys = {}, {}, None
    for slice_name, low, high in SLICES:
        results[slice_name], raw_reports[slice_name] = {}, {}
        for name, annos in detections.items():
            values, keys, report = evaluate(gt_annos, annos, low, high)
            results[slice_name][name] = values
            raw_reports[slice_name][name] = report
            metric_keys = keys
    deltas = {}
    for slice_name, variants in results.items():
        deltas[slice_name] = {
            name: {difficulty: values[difficulty] - variants['B0'][difficulty]
                   for difficulty in ('easy', 'moderate', 'hard')}
            for name, values in variants.items() if name != 'B0'
        }
    decisions = {}
    for variant in ('B1_vp_only', 'B2_all'):
        overall = deltas['all'][variant]['moderate']
        far = [deltas['30-45m'][variant]['moderate'],
               deltas['45m+'][variant]['moderate']]
        decisions[variant] = {
            'overall_moderate_gain_gt_threshold': bool(
                overall > args.minimum_moderate_gain),
            'both_far_slices_moderate_positive': bool(all(value > 0 for value in far)),
            'passes': bool(overall > args.minimum_moderate_gain
                           and all(value > 0 for value in far)),
        }
    decision = 'go_seed2048' if any(item['passes'] for item in decisions.values()) else 'stop_road'
    summary = {
        'experiment': 'VP-GP-P3A road-relative virtual feature encoding',
        'protocol': 'seed1024 B0/B1/B2; boxes, heads and post-processing unchanged',
        'distance_definition': 'camera-frame horizontal hypot(x,z); GT and detections filtered identically; DontCare retained',
        'minimum_moderate_gain': args.minimum_moderate_gain,
        'metric_keys': metric_keys,
        'result_paths': {key: str(value) for key, value in paths.items()},
        'ap': results, 'delta_ap': deltas,
        'variant_decisions': decisions, 'decision': decision,
    }
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = [
        '# VP-GP-P3A frozen summary', '',
        '**Decision: `%s`**' % decision, '',
        '| Slice | Variant | Easy | Moderate | Hard | Delta Moderate |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for slice_name, variants in results.items():
        for name, values in variants.items():
            delta = 0.0 if name == 'B0' else deltas[slice_name][name]['moderate']
            lines.append('| %s | %s | %.4f | %.4f | %.4f | %+.4f |' % (
                slice_name, name, values['easy'], values['moderate'],
                values['hard'], delta))
    lines.extend(['', 'Gate: overall Moderate gain > %.2f and both 30-45m / 45m+ Moderate gains > 0.'
                  % args.minimum_moderate_gain])
    (output_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    raw_dir = output_dir / 'raw_kitti_reports'
    raw_dir.mkdir()
    for slice_name, reports in raw_reports.items():
        for name, report in reports.items():
            (raw_dir / ('%s_%s.txt' % (slice_name.replace('+', 'plus'), name))).write_text(
                report, encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
