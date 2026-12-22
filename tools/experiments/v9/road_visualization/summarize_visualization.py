"""Small shared CSV/statistics helpers for V9-VIS."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


REGION = (5.0, 70.0, -8.0, 8.0)
PATCH_SIZE = (5.0, 2.0)
REGULARIZATION = 2.0
SIMILARITY_FIELDS = ('source_continuity_weight', 'source_continuity_angle_deg',
                     'source_boundary_gap_m', 'similarity_weight',
                     'target_neighbor_angle_deg', 'target_boundary_gap_m')


def number(value):
    return float(value) if value not in (None, '', 'None') else float('nan')


def truth(value):
    return str(value).lower() in ('true', '1')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else ['status'])
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def finite_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float('nan')


def error_summary(rows):
    errors = [number(row['height_mae_m']) for row in rows
              if truth(row['valid']) and np.isfinite(number(row['height_mae_m']))]
    return {'patch_count': len(rows), 'valid_patch_count': len(errors),
            'invalid_rate': 1.0 - float(len(errors)) / len(rows) if rows else None,
            'mean_mae_m': float(np.mean(errors)) if errors else None,
            'median_mae_m': float(np.median(errors)) if errors else None,
            'p90_mae_m': float(np.percentile(errors, 90)) if errors else None,
            'failure_rate_on_valid': float(np.mean(np.asarray(errors) > .2)) if errors else None,
            'catastrophic_rate_on_valid': float(np.mean(np.asarray(errors) > 1.)) if errors else None}


def write_report(output_dir, patches, bins, selection, source_summaries, hashes):
    groups = sorted(set((r['experiment'], r['density_band'], r['method']) for r in patches))
    aggregate = []
    for experiment, band, method in groups:
        values = [r for r in patches if (r['experiment'], r['density_band'], r['method'])
                  == (experiment, band, method)]
        aggregate.append(dict(error_summary(values), experiment=experiment,
                              density_band=band, method=method))
    high_similarity = [r for r in bins if r['metric'] == 'source_continuity_weight'
                       and r['lower'] == .75]
    summary = {'experiment': 'V9-VIS', 'diagnostic_only': True,
               'statistical_unit': 'patch (fold errors averaged before statistics)',
               'frozen_config': {'region': REGION, 'patch_size': PATCH_SIZE,
                                 'regularization': REGULARIZATION},
               'aggregate': aggregate, 'high_source_similarity_diagnostic': high_similarity,
               'selection': selection,
               'source_summaries': source_summaries, 'input_sha256': hashes,
               'limitations': [
                   'CSV does not contain chain origins: cumulative chain length unavailable in stage A.',
                   'R1-E CSV has source weight but not source angle or boundary gap.',
                   'H1 full-population reliable source geometry is not recoverable from CSV.',
                   'No RGB or intensity texture conclusion is made.',
                   'Selected-scene geometry is illustrative, not a full-population H1 estimate.']}
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    lines = ['# V9-VIS: frozen road geometry diagnostics', '',
             'All eligible CSV patches are analyzed before case selection. No GO/NO_GO is assigned.', '',
             '| Experiment | Band | Method | Valid/Total | Median MAE | P90 MAE | >0.2m | >1m |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    def fmt(value):
        return 'unavailable' if value is None else '%.4f' % value
    for row in aggregate:
        lines.append('| %s | %s | %s | %d/%d | %s | %s | %s | %s |' % (
            row['experiment'], row['density_band'], row['method'],
            row['valid_patch_count'], row['patch_count'], fmt(row['median_mae_m']),
            fmt(row['p90_mae_m']), fmt(row['failure_rate_on_valid']),
            fmt(row['catastrophic_rate_on_valid'])))
    lines += ['', '## Scientific interpretation', '',
              'H1: source-source continuity and target-neighbor consistency are separate quantities. '
              'Reliable source normals/boundaries are illustrated in stage B; full-population H1 remains unavailable.',
              'H2: see similarity_bins.csv and similarity_error.png for patch median/P90, failure and catastrophic rates. '
              'These are descriptive associations, not an independently validated reliability threshold.',
              'H3: the table above retains long tails and unavailable predictions. '
              'This diagnostic cannot establish that completed roads safely constrain virtual points.', '',
              '## High source continuity (weight >= 0.75; descriptive, not a safety gate)', '',
              '| Experiment | Band | Valid/Total | P90 MAE | >0.2m | >1m |',
              '|---|---|---:|---:|---:|---:|']
    for row in high_similarity:
        lines.append('| %s | %s | %d/%d | %s | %s | %s |' % (
            row['experiment'], row['density_band'], row['valid_patch_count'], row['patch_count'],
            fmt(row['p90_mae_m']), fmt(row['failure_rate_on_valid']), fmt(row['catastrophic_rate_on_valid'])))
    lines += ['', '## Selection', '', json.dumps(selection, indent=2), '', '## Limitations', '']
    lines += ['- ' + value for value in summary['limitations']]
    (output_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary
