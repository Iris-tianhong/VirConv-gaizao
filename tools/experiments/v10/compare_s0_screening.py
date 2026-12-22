"""Fixed-epoch A/B/C/D comparison; report contrasts without selecting checkpoints."""

import argparse
import csv
import json
from pathlib import Path

from .export_g1a import write_json


def training_sources(protocol):
    # These two reviewed revisions differ only in checkpoint/evaluation frequency.
    # Preserve actual provenance in protocol; normalize only these exact hashes.
    observation_only_revisions = {
        'aace04e82aeddfd111086abd22fac55ea28613dada0e8d328e3f29b812d6e9bd',
        '235700c0d8134c98adc89d217b80971cc38e767179812fb0c23b55459ee7fb73'}
    result = {}
    for path, sha in protocol['source_sha256'].items():
        name = path.replace('\\', '/').rsplit('/', 1)[-1]
        if name == 'evaluate_s0.py':
            continue  # The final evaluator hash is checked separately below.
        result[path] = ('s0-training-with-optional-tail-observations'
                        if name == 'train_s0_screening.py' and sha in observation_only_revisions else sha)
    return result


def compare(directories):
    runs = {}
    for directory in directories:
        protocol = json.loads((directory/'protocol.json').read_text(encoding='utf-8'))
        summary = json.loads((directory/'summary.json').read_text(encoding='utf-8'))
        bs2 = protocol.get('recipe') == 's0_bs2_adamw_cosine_v1'
        expected_steps = 60*protocol['train_frames']
        if bs2:
            if (protocol['train_frames'] % 2 or protocol.get('smoke_iters') != 0 or
                    protocol.get('steps_per_epoch') != protocol['train_frames']//2):
                raise ValueError('invalid formal BS2 schedule')
            expected_steps //= 2
        if summary['status'] != 'COMPLETE' or summary['epochs'] != 60 or summary['total_optimizer_steps'] != expected_steps:
            raise ValueError('incomplete 60-epoch screening: '+str(directory))
        if protocol['batch_size'] != (2 if bs2 else 1) or protocol['gradient_accumulation_steps'] != 1:
            raise ValueError('requires a recognized BS1/BS2 recipe without gradient accumulation')
        variant = protocol['variant']
        if variant in runs:
            raise ValueError('duplicate variant '+variant)
        runs[variant] = (protocol, summary)
    if set(runs) != {'A', 'B', 'C', 'D'}:
        raise ValueError('all four variants are required')
    baseline = runs['A'][0]
    for variant, (protocol, summary) in runs.items():
        if protocol.get('recipe') != baseline.get('recipe'):
            raise ValueError('cannot mix BS1 and BS2 optimizer recipes')
        if baseline.get('recipe') == 's0_bs2_adamw_cosine_v1':
            for key in ('optimization', 'steps_per_epoch', 'db_info_sha256',
                        'evaluation_batch_size', 'observation_epochs'):
                if protocol[key] != baseline[key]:
                    raise ValueError('{} protocol differs: {}'.format(variant, key))
        for key in ('seed', 'batch_size', 'gradient_accumulation_steps', 'epochs', 'lr',
                    'train_frames', 'validation_frames', 'frame_order', 'initial_model_sha256',
                    'frozen_lookup_sha256', 'effective_config', 'training_info_sha256',
                    'validation_info_sha256', 'selection', 'runtime'):
            if protocol[key] != baseline[key]:
                raise ValueError('{} protocol differs: {}'.format(variant, key))
        if training_sources(protocol) != training_sources(baseline):
            raise ValueError('{} training source hashes differ'.format(variant))
        evaluator = summary['final_metrics'].get('evaluator_sha256')
        if not evaluator or evaluator != runs['A'][1]['final_metrics'].get('evaluator_sha256'):
            raise ValueError('all final metrics must use the same recorded evaluator; repair older evaluations')
    models = {v: summary['final_metrics'] for v, (_, summary) in runs.items()}
    contrasts = {}
    for target, reference in [('B', 'A'), ('C', 'B'), ('D', 'B'), ('C', 'A'), ('D', 'A')]:
        a, b = models[target], models[reference]
        contrasts[target+'-'+reference] = dict(
            overall={k: a['overall'][k]-b['overall'][k] for k in a['overall']},
            range_ap={name: {k: a['range_ap'][name]['ap'][k]-b['range_ap'][name]['ap'][k]
                            for k in a['range_ap'][name]['ap']} for name in a['range_ap']})
    return dict(stage='S0 screening', status='COMPLETE_REVIEW_CONTRASTS', models=models,
                contrasts=contrasts, total_optimizer_steps=runs['A'][1]['total_optimizer_steps'],
                note='Single-seed paired BS{} results. No statistical-significance or automatic GO/NO-GO claim. Review B-A, C-B, D-B and 40m+ support; no best checkpoint selection.'.format(baseline['batch_size'])), runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, nargs=4, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    result, runs = compare(args.runs)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('use a fresh output directory')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir/'summary.json', result)
    lines = ['# S0 screening: final epoch 60', '', result['note'], '',
             '| Model | Range | Car 3D AP_R40 Easy | Moderate | Hard |', '|---|---|---:|---:|---:|']
    for variant in ('A', 'B', 'C', 'D'):
        m = result['models'][variant]
        for name, ap in [('overall', m['overall'])]+[(n, v['ap']) for n, v in m['range_ap'].items()]:
            lines.append('| {} | {} | {:.3f} | {:.3f} | {:.3f} |'.format(variant, name,
                *[ap['Car_3d/'+d+'_R40'] for d in ('easy', 'moderate', 'hard')]))
    lines += ['', '| Contrast | Overall Moderate delta | 40–60m Moderate delta | 60m+ Moderate delta | 40m+ Moderate delta |',
              '|---|---:|---:|---:|---:|']
    key = 'Car_3d/moderate_R40'
    for label, delta in result['contrasts'].items():
        lines.append('| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |'.format(label,
            delta['overall'][key], delta['range_ap']['40_60'][key],
            delta['range_ap']['60plus'][key], delta['range_ap']['40plus'][key]))
    lines += ['', 'Range AP is a custom ignored-region diagnostic; localization coverage and errors are in summary.json.']
    (args.output_dir/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    with (args.output_dir/'ap_vs_epoch.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['variant', 'epoch', 'easy', 'moderate', 'hard'])
        for variant, (_, summary) in sorted(runs.items()):
            for epoch, ap in sorted(summary['overall_ap_curve'].items(), key=lambda item: int(item[0])):
                writer.writerow([variant, epoch]+[ap['Car_3d/'+d+'_R40'] for d in ('easy', 'moderate', 'hard')])
    # A standard standalone chart; this does not change checkpoint selection.
    try:
        import matplotlib
    except ImportError:
        print(result['status']+'; matplotlib unavailable, AP curve saved as CSV')
        return
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharex=True)
    for variant, (_, summary) in sorted(runs.items()):
        ordered = sorted(summary['overall_ap_curve'].items(), key=lambda item: int(item[0]))
        for axis, difficulty in zip(axes, ('easy', 'moderate', 'hard')):
            axis.plot([int(e) for e, _ in ordered], [ap['Car_3d/'+difficulty+'_R40'] for _, ap in ordered],
                      marker='o', label=variant)
            axis.set_title(difficulty.capitalize())
            axis.set_xlabel('Epoch')
            axis.set_ylabel('Car 3D AP_R40 (%)')
            axis.grid(alpha=.3)
    axes[-1].legend()
    figure.tight_layout()
    figure.savefig(str(args.output_dir/'ap_vs_epoch.png'), dpi=180)
    plt.close(figure)
    print(result['status'])


if __name__ == '__main__':
    main()
