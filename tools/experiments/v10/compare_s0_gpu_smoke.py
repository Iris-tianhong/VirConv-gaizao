"""Compare independent P6C runs and verify paired initialization and data."""

import argparse
import json
from pathlib import Path

from .export_g1a import write_json


def compare(directories):
    runs = {}
    for directory in directories:
        protocol = json.loads((directory/'protocol.json').read_text(encoding='utf-8'))
        summary = json.loads((directory/'summary.json').read_text(encoding='utf-8'))
        rows = [json.loads(line) for line in (directory/'iterations.jsonl').read_text(encoding='utf-8').splitlines() if line]
        variant = protocol['variant']
        if protocol['batch_size'] != 1 or protocol.get('gradient_accumulation_steps') != 1:
            raise ValueError('requires the Batch=1 protocol without gradient accumulation')
        if variant in runs:
            raise ValueError('duplicate variant '+variant)
        if summary['status'] != 'VARIANT_PASS' or len(rows) != protocol['iterations']:
            raise ValueError('incomplete or failed run '+variant)
        if not summary['loss_finite'] or not summary['grad_finite'] or summary['oom_or_cuda_errors']:
            raise ValueError('nonfinite values or CUDA error '+variant)
        runs[variant] = (protocol, summary, rows)
    if not {'A', 'C'}.issubset(runs):
        raise ValueError('A and C runs are required')
    baseline = runs['A']
    for variant, (protocol, summary, rows) in runs.items():
        for key in ('seed', 'batch_size', 'gradient_accumulation_steps', 'scheduler_iterations_per_epoch',
                    'init', 'initial_model_sha256', 'checkpoint',
                    'frozen_lookup_sha256', 'original_config', 'effective_config', 'runtime', 'source_sha256'):
            if protocol[key] != baseline[0][key]:
                raise ValueError('{} differs from baseline: {}'.format(variant, key))
        if variant in ('A', 'C') and (protocol['iterations'] < 20 or protocol['warmup'] < 5):
            raise ValueError('A/C need at least 20 iterations with at least 5 warmup')
        if variant == 'C' and (protocol['iterations'], protocol['warmup']) != (baseline[0]['iterations'], baseline[0]['warmup']):
            raise ValueError('A/C iteration and warmup counts must match')
        if variant in ('B', 'D') and len(rows) < 5:
            raise ValueError('B/D need at least 5 path-check iterations')
        if len(rows) > len(baseline[2]):
            raise ValueError('variant run is longer than paired baseline')
        for a, b in zip(baseline[2], rows):
            for key in ('requested_frames', 'actual_frames', 'center_hashes'):
                if a[key] != b[key]:
                    raise ValueError('{} {} differs at iteration {}'.format(variant, key, b['iteration']))
    return dict(stage='S0-P6C', status='GO' if set(runs) == {'A', 'B', 'C', 'D'} else 'AC_PASS',
                paired_initialization_and_centers=True,
                missing_variants=sorted({'A', 'B', 'C', 'D'}-set(runs)),
                models={key: value[1] for key, value in runs.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, nargs='+', required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    result = compare(args.runs)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('use a fresh comparison output directory')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir/'summary.json', result)
    lines = ['# P6C comparison', '', 'Status: '+result['status'],
             'Batch=1, no gradient accumulation. Initial model and native center data matched across variants.', '',
             '| Variant | Allocated GiB | Reserved GiB | Data P50/P90 ms | Iter P50/P90 ms | Forward P50 ms | Backward P50 ms | MM voxels P50 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for variant in sorted(result['models']):
        m = result['models'][variant]
        lines.append('| {} | {:.3f} | {:.3f} | {:.1f}/{:.1f} | {:.1f}/{:.1f} | {:.1f} | {:.1f} | {:.0f} |'.format(
            variant, m['peak_gpu_allocated_bytes']/1024**3, m['peak_gpu_reserved_bytes']/1024**3,
            m['data_ms']['p50'], m['data_ms']['p90'], m['iter_ms']['p50'], m['iter_ms']['p90'],
            m['forward_ms']['p50'], m['backward_ms']['p50'], m['input_voxels_mm']['p50']))
    lines += ['', '| Variant | Branch | Layer | Active sites P50/P90 |', '|---|---|---|---:|']
    for variant, m in sorted(result['models'].items()):
        for branch, levels in sorted(m['active_sites'].items()):
            for level, stats in sorted(levels.items()):
                if stats is not None:
                    lines.append('| {} | {} | {} | {:.0f}/{:.0f} |'.format(variant, branch, level, stats['p50'], stats['p90']))
    lines += ['', 'Data uses serial workers=0 and includes trace/side audit overhead for B/C/D.',
              'GPU times synchronize stage boundaries. Diagnostic scans excluded from iter_ms.',
              'Memory peaks include warmup and diagnostics. Loss values are not ranked. No AP measured.']
    (args.output_dir/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('P6C '+result['status'])


if __name__ == '__main__':
    main()
