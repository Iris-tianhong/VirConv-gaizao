"""Distance-stratified post-analysis for V7 geometry-support cues.

The input is one or more ``per_object.csv`` files produced by
``screen_road_cues.py``.  This script does not read KITTI or rerun inference.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .screen_road_cues import binary_auc, summarize_feature


FEATURES = (
    'virtual_count',
    'lidar_count',
    'road_local_point_count',
    'road_nearest_point_xy_distance_m',
    'virtual_lidar_centroid_xy_gap_m',
    'virtual_road_anomaly_ratio',
    'virtual_height_p10_m',
    'initial_bottom_abs_road_residual_m',
)

REPORT_BINS = (
    (0.0, 15.0, '0-15m'),
    (15.0, 30.0, '15-30m'),
    (30.0, 45.0, '30-45m'),
    (45.0, 50.0, '45-50m'),
    (50.0, 55.0, '50-55m'),
    (55.0, 60.0, '55-60m'),
    (60.0, float('inf'), '60m+'),
)


def read_rows(path):
    rows = []
    with path.open('r', newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in ('distance_m', 'xy_gain', *FEATURES)
                   if name not in reader.fieldnames]
        if missing:
            raise KeyError(f'{path} misses columns: {missing}')
        for source in reader:
            row = {'distance_m': float(source['distance_m']),
                   'xy_gain': float(source['xy_gain'])}
            for feature in FEATURES:
                row[feature] = float(source[feature])
            rows.append(row)
    if not rows:
        raise ValueError(f'empty input: {path}')
    return rows


def rows_in_range(rows, lower, upper):
    return [row for row in rows if lower <= row['distance_m'] < upper]


def five_meter_bins(rows):
    finite_distance = [row['distance_m'] for row in rows
                       if np.isfinite(row['distance_m'])]
    if not finite_distance:
        return []
    upper = max(65, int(np.ceil(max(finite_distance) / 5.0) * 5))
    bins = [(float(x), float(x + 5), f'{x}-{x + 5}m')
            for x in range(0, upper, 5)]
    bins.append((float(upper), float('inf'), f'{upper}m+'))
    return bins


def stratified_auc(rows, feature, threshold, bins):
    """Pair-count-weighted within-distance-bin AUC (higher predicts harm)."""
    strata = []
    weighted_auc = 0.0
    total_weight = 0
    for lower, upper, label in bins:
        subset = rows_in_range(rows, lower, upper)
        values = np.asarray([row[feature] for row in subset], dtype=np.float64)
        gains = np.asarray([row['xy_gain'] for row in subset], dtype=np.float64)
        finite = np.isfinite(values) & np.isfinite(gains)
        harmed = finite & (gains > threshold)
        beneficial = finite & (gains < -threshold)
        keep = harmed | beneficial
        positive_count = int(harmed.sum())
        negative_count = int(beneficial.sum())
        if positive_count and negative_count:
            auc = float(binary_auc(values[keep], harmed[keep]))
            weight = positive_count * negative_count
            weighted_auc += auc * weight
            total_weight += weight
        else:
            auc, weight = float('nan'), 0
        strata.append({
            'slice': label,
            'object_count': len(subset),
            'harmed_count': positive_count,
            'beneficial_count': negative_count,
            'auc_higher_value_predicts_harm': auc,
            'pair_weight': weight,
        })
    auc = weighted_auc / total_weight if total_weight else float('nan')
    return {
        'feature': feature,
        'stratified_auc_higher_value_predicts_harm': float(auc),
        'stratified_direction_free_auc': float(max(auc, 1 - auc)) if np.isfinite(auc) else float('nan'),
        'pair_weight': total_weight,
        'strata': strata,
    }


def analyze_dataset(rows, thresholds):
    fine_bins = five_meter_bins(rows)
    result = {'object_count': len(rows), 'thresholds': {}}
    for threshold in thresholds:
        report_slices = {}
        for lower, upper, label in REPORT_BINS:
            subset = rows_in_range(rows, lower, upper)
            report_slices[label] = {
                'object_count': len(subset),
                'features': [summarize_feature(subset, feature, threshold)
                             for feature in FEATURES],
            }
        result['thresholds'][str(threshold)] = {
            'overall': [summarize_feature(rows, feature, threshold)
                        for feature in FEATURES],
            'report_slices': report_slices,
            'five_meter_stratified': [
                stratified_auc(rows, feature, threshold, fine_bins)
                for feature in FEATURES
            ],
        }
    return result


def feature_map(rows):
    return {row['feature']: row for row in rows}


def write_report(result, path):
    lines = ['# V7 distance-confounding analysis', '']
    for dataset_name, dataset in result['datasets'].items():
        lines.extend([f'## {dataset_name}', '',
                      f"Objects: {dataset['object_count']}", ''])
        for threshold, analysis in dataset['thresholds'].items():
            lines.extend([f'### |XY gain| > {threshold}', '',
                          'Five-metre distance-stratified AUC:', '',
                          '| Feature | Stratified AUC | Direction-free AUC |',
                          '|---|---:|---:|'])
            for row in analysis['five_meter_stratified']:
                lines.append(
                    f"| {row['feature']} | "
                    f"{row['stratified_auc_higher_value_predicts_harm']:.4f} | "
                    f"{row['stratified_direction_free_auc']:.4f} |")
            lines.extend(['', 'Far-distance narrow slices:', '',
                          '| Slice | N | Feature | AUC | Harmed | Beneficial |',
                          '|---|---:|---|---:|---:|---:|'])
            for label in ('45-50m', '50-55m', '55-60m', '60m+'):
                slice_result = analysis['report_slices'][label]
                mapped = feature_map(slice_result['features'])
                for feature in FEATURES[:5]:
                    row = mapped[feature]
                    auc = row.get('auc_higher_value_predicts_harm', float('nan'))
                    lines.append(
                        f"| {label} | {slice_result['object_count']} | {feature} | "
                        f"{auc:.4f} | {row['harmed_count']} | {row['beneficial_count']} |")
            lines.append('')
    lines.append('A stratified AUC near 0.5 means the overall association was largely explained by distance.')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_input(value):
    if '=' not in value:
        raise argparse.ArgumentTypeError('input must be NAME=PATH')
    name, raw_path = value.split('=', 1)
    if not name or not raw_path:
        raise argparse.ArgumentTypeError('input must be NAME=PATH')
    return name, Path(raw_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', action='append', type=parse_input, required=True,
                        help='Repeatable NAME=per_object.csv')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--thresholds', type=float, nargs='+',
                        default=[0.005, 0.01, 0.03])
    args = parser.parse_args()
    if len({name for name, _ in args.input}) != len(args.input):
        raise ValueError('input names must be unique')
    thresholds = sorted(set(args.thresholds))
    if any(value <= 0 for value in thresholds):
        raise ValueError('thresholds must be positive')
    result = {
        'status': 'complete',
        'definition': 'Pair-count-weighted AUC computed within 5m distance strata.',
        'features': list(FEATURES),
        'datasets': {},
    }
    for name, path in args.input:
        result['datasets'][name] = analyze_dataset(read_rows(path), thresholds)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'summary.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(result, output_dir / 'report.md')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
