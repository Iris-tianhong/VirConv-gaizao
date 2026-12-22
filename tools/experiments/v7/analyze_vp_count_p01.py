"""VP-GP-P0.1: explain the direction of the surviving VP-count signal.

Reads only VP-GP-P0 ``per_proposal.csv``.  No detector, point cloud, model,
NMS, or AP evaluation is run.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


DISTANCE_SLICES = ('0-15m', '15-30m', '30-45m', '45m+')


def load_rows(path):
    required = {'seed_name', 'frame_id', 'distance_slice', 'xy_gain', 'vp_count'}
    rows = []
    with path.open('r', newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise KeyError('per_proposal.csv misses: %s' % sorted(missing))
        for source in reader:
            rows.append({
                'seed_name': source['seed_name'],
                'frame_id': source['frame_id'],
                'distance_slice': source['distance_slice'],
                'xy_gain': float(source['xy_gain']),
                'vp_count': float(source['vp_count']),
            })
    if not rows:
        raise ValueError('per_proposal.csv is empty')
    return rows


def group_name(gain, threshold):
    if gain > threshold:
        return 'H'
    if gain < -threshold:
        return 'B'
    return 'N'


def spearman(values, gains):
    from scipy.stats import spearmanr
    if len(values) < 3:
        return float('nan')
    return float(spearmanr(values, gains)[0])


def group_statistics(rows, seed_name, distance_slice, threshold):
    output = []
    for group in ('H', 'N', 'B'):
        values = np.asarray([
            row['vp_count'] for row in rows
            if group_name(row['xy_gain'], threshold) == group
        ], dtype=np.float64)
        output.append({
            'seed_name': seed_name,
            'distance_slice': distance_slice,
            'group': group,
            'count': len(values),
            'vp_count_median': float(np.median(values)) if len(values) else float('nan'),
            'vp_count_q25': float(np.percentile(values, 25)) if len(values) else float('nan'),
            'vp_count_q75': float(np.percentile(values, 75)) if len(values) else float('nan'),
        })
    return output


def equal_frequency_quintiles(rows, seed_name, distance_slice, threshold):
    ordered = sorted(rows, key=lambda row: row['vp_count'])
    output = []
    if not ordered:
        return output
    for quintile, indices in enumerate(np.array_split(np.arange(len(ordered)), 5), 1):
        subset = [ordered[int(index)] for index in indices]
        counts = np.asarray([row['vp_count'] for row in subset], dtype=np.float64)
        gains = np.asarray([row['xy_gain'] for row in subset], dtype=np.float64)
        output.append({
            'seed_name': seed_name,
            'distance_slice': distance_slice,
            'quintile': quintile,
            'proposal_count': len(subset),
            'vp_count_min': float(counts.min()),
            'vp_count_median': float(np.median(counts)),
            'vp_count_max': float(counts.max()),
            'harmed_rate': float(np.mean(gains > threshold)),
            'neutral_rate': float(np.mean(np.abs(gains) <= threshold)),
            'beneficial_rate': float(np.mean(gains < -threshold)),
            'median_xy_gain': float(np.median(gains)),
        })
    return output


def monotonic_direction(quintiles):
    rates = np.asarray([row['harmed_rate'] for row in quintiles], dtype=np.float64)
    rho = spearman(np.arange(1, len(rates) + 1, dtype=np.float64), rates)
    if np.isfinite(rho) and rho <= -0.7:
        direction = 'harm_decreases_with_vp_count'
    elif np.isfinite(rho) and rho >= 0.7:
        direction = 'harm_increases_with_vp_count'
    else:
        direction = 'not_monotonic'
    return rho, direction


def analyze(rows, threshold):
    group_rows, quintile_rows, trend_rows = [], [], []
    seed_names = list(dict.fromkeys(row['seed_name'] for row in rows))
    for seed_name in seed_names:
        seed_rows = [row for row in rows if row['seed_name'] == seed_name]
        for distance_slice in ('all',) + DISTANCE_SLICES:
            subset = (seed_rows if distance_slice == 'all' else
                      [row for row in seed_rows
                       if row['distance_slice'] == distance_slice])
            if not subset:
                continue
            group_rows.extend(group_statistics(
                subset, seed_name, distance_slice, threshold))
            quintiles = equal_frequency_quintiles(
                subset, seed_name, distance_slice, threshold)
            quintile_rows.extend(quintiles)
            counts = np.asarray([row['vp_count'] for row in subset], dtype=np.float64)
            gains = np.asarray([row['xy_gain'] for row in subset], dtype=np.float64)
            rho, direction = monotonic_direction(quintiles)
            trend_rows.append({
                'seed_name': seed_name,
                'distance_slice': distance_slice,
                'proposal_count': len(subset),
                'vp_count_xy_gain_spearman': spearman(counts, gains),
                'quintile_harmed_rate_spearman': rho,
                'quintile_direction': direction,
                'lowest_quintile_harmed_rate': quintiles[0]['harmed_rate'],
                'highest_quintile_harmed_rate': quintiles[-1]['harmed_rate'],
                'harm_rate_drop_low_to_high': (
                    quintiles[0]['harmed_rate'] - quintiles[-1]['harmed_rate']),
            })
    return seed_names, group_rows, quintile_rows, trend_rows


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(summary, group_rows, trend_rows, path):
    groups = {(row['seed_name'], row['distance_slice'], row['group']): row
              for row in group_rows}
    lines = [
        '# VP-GP-P0.1 VP-count direction', '',
        'This is a read-only analysis of the existing P0 per-proposal table.', '',
        '## Overall H/N/B distribution', '',
        '| Seed | H median [IQR] | N median [IQR] | B median [IQR] | Spearman |',
        '|---|---:|---:|---:|---:|',
    ]
    for seed in summary['seed_names']:
        h, n, b = (groups[(seed, 'all', label)] for label in ('H', 'N', 'B'))
        trend = next(row for row in trend_rows
                     if row['seed_name'] == seed and row['distance_slice'] == 'all')
        cell = lambda row: '{:.0f} [{:.0f}, {:.0f}]'.format(
            row['vp_count_median'], row['vp_count_q25'], row['vp_count_q75'])
        lines.append('| {} | {} | {} | {} | {:.4f} |'.format(
            seed, cell(h), cell(n), cell(b), trend['vp_count_xy_gain_spearman']))
    lines.extend([
        '', '## Within-distance quintile trends', '',
        '| Seed | Distance | Lowest-Q harmed | Highest-Q harmed | Drop | Trend |',
        '|---|---|---:|---:|---:|---|',
    ])
    for row in trend_rows:
        if row['distance_slice'] == 'all':
            continue
        lines.append('| {seed_name} | {distance_slice} | {low:.3f} | {high:.3f} | {drop:.3f} | {direction} |'.format(
            seed_name=row['seed_name'], distance_slice=row['distance_slice'],
            low=row['lowest_quintile_harmed_rate'],
            high=row['highest_quintile_harmed_rate'],
            drop=row['harm_rate_drop_low_to_high'],
            direction=row['quintile_direction']))
    lines.extend([
        '', 'Interpretation: a negative direction means low VP support is associated '
        'with Fusion XY harm. This remains association evidence, not causal proof.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--p0_dir', type=Path, required=True,
                        help='Directory containing VP-GP-P0 per_proposal.csv.')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--gain_threshold', type=float, default=0.01)
    return parser.parse_args()


def main():
    args = parse_args()
    source = args.p0_dir.resolve() / 'per_proposal.csv'
    rows = load_rows(source)
    seed_names, groups, quintiles, trends = analyze(rows, args.gain_threshold)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / 'vp_count_groups.csv', groups)
    write_csv(output_dir / 'vp_count_quintiles.csv', quintiles)
    write_csv(output_dir / 'vp_count_trends.csv', trends)
    all_trends = [row for row in trends if row['distance_slice'] == 'all']
    within_distance = [row for row in trends if row['distance_slice'] != 'all']
    summary = {
        'status': 'complete',
        'experiment': 'VP-GP-P0.1',
        'source': str(source),
        'seed_names': seed_names,
        'gain_threshold': args.gain_threshold,
        'overall_direction_consistent': all(
            row['quintile_direction'] == 'harm_decreases_with_vp_count'
            and row['vp_count_xy_gain_spearman'] < 0 for row in all_trends),
        'within_distance_monotonic_count': sum(
            row['quintile_direction'] == 'harm_decreases_with_vp_count'
            for row in within_distance),
        'within_distance_comparison_count': len(within_distance),
        'conclusion': ('low_vp_support_associated_with_fusion_xy_harm'
                       if all(row['quintile_direction'] ==
                              'harm_decreases_with_vp_count'
                              for row in all_trends) else 'inconclusive'),
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_report(summary, groups, trends, output_dir / 'report.md')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
