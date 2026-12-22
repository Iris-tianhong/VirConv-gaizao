"""Stage A: analyze all R1/R1-E CSV patches and select reproducible cases."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .select_cases import patch_key, select_cases
from .chinese_labels import translate_figure
from .summarize_visualization import (
    SIMILARITY_FIELDS, error_summary, finite_mean, number, read_csv, sha256,
    truth, write_csv, write_report)


def load_experiment(directory, experiment):
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    if summary.get('regularization', 2.) != 2.:
        raise ValueError('V9-VIS requires frozen regularization=2: %s' % directory)
    for name, expected in [('min_seed_points', 20), ('min_target_points', 4),
                           ('local_baseline_min_points', 4), ('seed_baseline_min_points', 20)]:
        if summary.get(name, expected) != expected:
            raise ValueError('non-frozen %s in %s' % (name, directory))
    folds = defaultdict(list)
    for row in read_csv(directory / 'per_holdout.csv'):
        row['experiment'] = experiment
        folds[patch_key(row) + (row['method'],)].append(row)
    originals = {}
    for row in read_csv(directory / 'per_patch.csv'):
        row['experiment'] = experiment
        key = patch_key(row) + (row['method'],)
        if key in originals:
            raise ValueError('duplicate per_patch row: %s' % (key,))
        originals[key] = row
    if set(originals) != set(folds):
        raise ValueError('per_patch/per_holdout keys disagree: %s' % directory)
    patches = []
    for key, values in sorted(folds.items()):
        row = originals[key]
        count = int(row.get('patch_point_count', row.get('target_point_count')))
        indices = [int(v['holdout_index']) for v in values]
        if sorted(indices) != list(range(count)):
            raise ValueError('missing/duplicate leave-one-out folds: %s' % (key,))
        errors = [number(v['absolute_error_m']) for v in values if truth(v['valid'])]
        if not np.isfinite(errors).all():
            raise ValueError('valid fold contains nonfinite error: %s' % (key,))
        valid = len(errors) == count
        mae = float(np.mean(errors)) if errors else float('nan')
        if valid != truth(row['valid']) or not np.isclose(
                mae, number(row['height_mae_m']), atol=1e-8, rtol=1e-6, equal_nan=True):
            raise ValueError('per_patch error disagrees with folds: %s' % (key,))
        item = {'experiment': experiment, 'frame_id': key[1], 'patch_x': key[2],
                'patch_y': key[3], 'method': key[4], 'density_band': row['density_band'],
                'point_count': count, 'valid': valid, 'height_mae_m': mae,
                'holdout_p90_m': float(np.percentile(errors, 90)) if errors else float('nan'),
                'source_target_distance_m': (5. * number(row['source_gap_patches'])
                                             if valid and 'source_gap_patches' in row else
                                             5. if valid and key[4] in ('neighbor', 'similarity_guided')
                                             else float('nan')),
                'chain_length_patches': float('nan')}
        # Diagnostics repeated on baseline rows describe Guided, not that baseline.
        for field in SIMILARITY_FIELDS:
            item[field] = (finite_mean([number(v.get(field)) for v in values])
                           if key[4] in ('similarity_guided', 'recursive_r05') else float('nan'))
        if count <= 4:
            # With <=3 retained observations these are not reliable target normals;
            # the core's similarity_weight field actually contains source weight.
            for field in ('similarity_weight', 'target_neighbor_angle_deg', 'target_boundary_gap_m'):
                item[field] = float('nan')
        patches.append(item)
    return patches, dict(folds), summary


def binned_statistics(patches):
    output = []
    fields = [('source_continuity_weight', [0., .25, .5, .75, 1.000001]),
              ('source_continuity_angle_deg', [0., 1., 3., 5., 15., float('inf')]),
              ('source_boundary_gap_m', [0., .02, .05, .1, .2, float('inf')]),
              ('similarity_weight', [0., .25, .5, .75, 1.000001])]
    for experiment in ('R1', 'R1-E'):
        for band in ('all', '40-50m', '50-60m', '60-70m'):
            for field, edges in fields:
                for low, high in zip(edges[:-1], edges[1:]):
                    values = [r for r in patches if r['experiment'] == experiment
                              and r['method'] in ('similarity_guided', 'recursive_r05')
                              and (band == 'all' or r['density_band'] == band)
                              and low <= number(r[field]) < high]
                    output.append(dict(error_summary(values), experiment=experiment,
                                       density_band=band, metric=field, lower=low, upper=high,
                                       similarity_type=('target_neighbor' if field == 'similarity_weight'
                                                        else 'source_source')))
    return output


def pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC',
                                      'WenQuanYi Zen Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def plot_analysis(output_dir, patches, bins, summaries):
    plt = pyplot()
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for i, experiment in enumerate(('R1', 'R1-E')):
        values = [r for r in patches if r['experiment'] == experiment
                  and r['method'] in ('similarity_guided', 'recursive_r05') and r['valid']]
        for field, label, color in [('source_continuity_weight', 'Source-source', 'tab:blue'),
                                    ('similarity_weight', 'Target-neighbor (>3 input)', 'tab:orange')]:
            data = [r for r in values if np.isfinite(number(r[field]))
                    and (field != 'similarity_weight' or int(r['point_count']) > 4)]
            axes[i, 0].scatter([r[field] for r in data], [r['height_mae_m'] for r in data],
                               s=8, alpha=.35, label=label, color=color)
            selected_bins = [r for r in bins if r['experiment'] == experiment
                             and r['density_band'] == 'all' and r['metric'] == field]
            for stat, style in [('median_mae_m', '-'), ('p90_mae_m', '--')]:
                b = [r for r in selected_bins if r[stat] is not None]
                axes[i, 1].plot([(r['lower'] + min(r['upper'], 1.)) / 2 for r in b],
                                [r[stat] for r in b], style, color=color, label=label + ' ' + stat)
            for stat, style in [('failure_rate_on_valid', '-'), ('catastrophic_rate_on_valid', '--')]:
                b = [r for r in selected_bins if r[stat] is not None]
                axes[i, 2].plot([(r['lower'] + min(r['upper'], 1.)) / 2 for r in b],
                                [r[stat] for r in b], style, color=color, label=label + ' ' + stat)
        for j, ax in enumerate(axes[i]):
            ax.set_title(experiment + ': ' + ('patch scatter', 'median / P90', 'failure / catastrophe')[j])
            ax.set_xlabel('Continuity weight'); ax.set_ylabel('Patch MAE (m)' if j < 2 else 'Rate on valid patches')
            ax.legend(fontsize=6); ax.grid(alpha=.2)
    translate_figure(fig)
    fig.tight_layout(); fig.savefig(str(output_dir / 'similarity_error.png'), dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for (experiment, method) in sorted(set((r['experiment'], r['method']) for r in patches)):
        values = [r for r in patches if r['experiment'] == experiment and r['method'] == method and r['valid']]
        for ax, field in zip(axes[:2], ('patch_x', 'source_target_distance_m')):
            xs = sorted(set(number(r[field]) for r in values if np.isfinite(number(r[field]))))
            ys = [np.percentile([r['height_mae_m'] for r in values if number(r[field]) == x], 90) for x in xs]
            ax.plot([5 + x * 5 + 2.5 if field == 'patch_x' else x for x in xs], ys,
                    '.-', label=experiment + ' ' + method)
    axes[0].set_xlabel('Target patch center x (m)'); axes[1].set_xlabel('Immediate source-target gap (m)')
    for ax in axes[:2]:
        ax.set_ylabel('Patch MAE P90 (m)'); ax.grid(alpha=.2); ax.legend(fontsize=6)
    axes[2].text(.05, .5, 'Cumulative chain length unavailable in CSV.\n'
                 'Stage B reconstructs it for selected cases only.\n'
                 'Immediate neighbor gap is NOT chain length.', transform=axes[2].transAxes)
    axes[2].axis('off')
    translate_figure(fig)
    fig.tight_layout(); fig.savefig(str(output_dir / 'propagation_error.png'), dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, experiment in zip(axes, ('R1', 'R1-E')):
        rows = summaries[experiment].get('coverage', [])
        labels = [r['density_band'] + (' N=%s' % r['target_point_count'] if 'target_point_count' in r else '') for r in rows]
        total = [r.get('observed_patch_count', r.get('target_patch_count', 0)) for r in rows]
        available = [r.get('source_chain_available_count', r.get('recursive_r05_available', 0)) for r in rows]
        x = np.arange(len(rows)); ax.bar(x - .2, total, .4, label='Observed / target')
        ax.bar(x + .2, available, .4, label='Source chain available')
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
        ax.set_title(experiment + ' CSV coverage (empty grid cells not in CSV)'); ax.legend(fontsize=7)
    translate_figure(fig)
    fig.tight_layout(); fig.savefig(str(output_dir / 'coverage.png'), dpi=160); plt.close(fig)


def analyze(r1_dir, r1e_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    patches, folds, summaries, hashes = [], {}, {}, {}
    for experiment, directory in [('R1', r1_dir), ('R1-E', r1e_dir)]:
        p, f, s = load_experiment(directory, experiment)
        patches.extend(p); folds.update(f); summaries[experiment] = s
        for name in ('per_holdout.csv', 'per_patch.csv', 'summary.json'):
            hashes[str((directory / name).absolute())] = sha256(directory / name)
    bins = binned_statistics(patches)
    selected, selection = select_cases(patches, folds, summaries)
    write_csv(output_dir / 'similarity_vs_error.csv', patches)
    write_csv(output_dir / 'similarity_bins.csv', bins)
    distance = []
    source_distance = []
    for experiment, method in sorted(set((r['experiment'], r['method']) for r in patches)):
        values = [r for r in patches if r['experiment'] == experiment and r['method'] == method]
        for band in ('40-50m', '50-60m', '60-70m'):
            distance.append(dict(error_summary([r for r in values if r['density_band'] == band]),
                                 experiment=experiment, method=method, density_band=band))
        for gap in sorted(set(r['source_target_distance_m'] for r in values if np.isfinite(r['source_target_distance_m']))):
            source_distance.append(dict(error_summary([r for r in values if r['source_target_distance_m'] == gap]),
                                        experiment=experiment, method=method, source_target_distance_m=gap))
    write_csv(output_dir / 'distance_vs_error.csv', distance)
    write_csv(output_dir / 'source_distance_vs_error.csv', source_distance)
    write_csv(output_dir / 'selected_cases.csv', selected)
    summary = write_report(output_dir, patches, bins, selection, summaries, hashes)
    plot_analysis(output_dir, patches, bins, summaries)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r1_dir', type=Path, required=True)
    parser.add_argument('--r1e_dir', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.r1_dir, args.r1e_dir, args.output_dir)
    print(json.dumps(result['selection'], indent=2))


if __name__ == '__main__':
    main()
