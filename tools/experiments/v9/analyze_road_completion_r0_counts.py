"""Summarize Sparse-vs-Neighbor R0 errors by observed road-point count."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


BUCKETS = (
    ('N<=3', lambda n: n <= 3),
    ('N=4-5', lambda n: 4 <= n <= 5),
    ('N=6-10', lambda n: 6 <= n <= 10),
    ('N>10', lambda n: n > 10),
)


def bucket_name(count):
    for name, predicate in BUCKETS:
        if predicate(count):
            return name
    raise AssertionError('unreachable')


def load_rows(path):
    rows = []
    with path.open('r', newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['method'] not in ('sparse_fit', 'neighbor'):
                continue
            valid = row['valid'].lower() == 'true'
            rows.append({
                'frame_id': row['frame_id'], 'patch_x': int(row['patch_x']),
                'patch_y': int(row['patch_y']), 'repeat': int(row['repeat']),
                'retention': float(row['retention']), 'method': row['method'],
                'sparse_point_count': int(row['sparse_point_count']),
                'height_mae_m': (float(row['height_mae_m']) if valid else float('nan')),
                'angle_error_deg': (float(row['angle_error_deg']) if valid else float('nan')),
                'failed': row['failed'].lower() == 'true', 'valid': valid,
            })
    return rows


def analyze(rows):
    groups, paired = defaultdict(list), defaultdict(dict)
    for row in rows:
        name = bucket_name(row['sparse_point_count'])
        groups[(name, row['method'])].append(row)
        key = (row['frame_id'], row['patch_x'], row['patch_y'],
               row['retention'], row['repeat'])
        if row['valid']:
            paired[(name, key)][row['method']] = row['height_mae_m']
    aggregate = []
    for name, _ in BUCKETS:
        for method in ('sparse_fit', 'neighbor'):
            values = groups.get((name, method), [])
            valid = [row for row in values if row['valid']]
            aggregate.append({
                'point_count_bucket': name, 'method': method,
                'sample_count': len(values),
                'height_mae_m': (float(np.mean([row['height_mae_m'] for row in valid]))
                                 if valid else None),
                'angle_error_deg': (float(np.mean([row['angle_error_deg'] for row in valid]))
                                    if valid else None),
                'failure_rate': (float(np.mean([row['failed'] for row in values]))
                                 if values else None),
            })
    crossover = []
    for name, _ in BUCKETS:
        pairs = [value for (bucket, _), value in paired.items()
                 if bucket == name and 'sparse_fit' in value and 'neighbor' in value]
        crossover.append({
            'point_count_bucket': name, 'paired_sample_count': len(pairs),
            'neighbor_win_rate': (float(np.mean([
                value['neighbor'] < value['sparse_fit'] for value in pairs]))
                                  if pairs else None),
            'mean_neighbor_minus_sparse_mae_m': (float(np.mean([
                value['neighbor'] - value['sparse_fit'] for value in pairs]))
                                                 if pairs else None),
        })
    return {'aggregate': aggregate, 'paired_crossover': crossover}


def write_outputs(output_dir, result, source):
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(result)
    payload['source_csv'] = str(source.resolve())
    (output_dir / 'point_count_diagnostic.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    lookup = {(row['point_count_bucket'], row['method']): row
              for row in result['aggregate']}
    cross = {row['point_count_bucket']: row for row in result['paired_crossover']}
    lines = ['# R0 point-count diagnostic', '',
             '| Observed points | Sparse MAE | Neighbor MAE | Neighbor win rate | Paired N |',
             '|---|---:|---:|---:|---:|']
    for name, _ in BUCKETS:
        sparse, neighbor = lookup[(name, 'sparse_fit')], lookup[(name, 'neighbor')]
        paired = cross[name]
        metric = lambda row: ('n/a' if row['height_mae_m'] is None
                              else '%.4f m' % row['height_mae_m'])
        rate = ('n/a' if paired['neighbor_win_rate'] is None
                else '%.2f%%' % (100 * paired['neighbor_win_rate']))
        lines.append('| %s | %s | %s | %s | %d |' % (
            name, metric(sparse), metric(neighbor), rate,
            paired['paired_sample_count']))
    (output_dir / 'point_count_diagnostic.md').write_text(
        '\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_csv', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path)
    args = parser.parse_args()
    result = analyze(load_rows(args.input_csv))
    write_outputs(args.output_dir or args.input_csv.parent, result, args.input_csv)
    print(json.dumps(result['paired_crossover'], ensure_ascii=False))


if __name__ == '__main__':
    main()
