"""Combine two frozen-policy held-out V6-P1 evaluations into one decision."""

import argparse
import json
from pathlib import Path

from .v6_quick_oracle import write_json
from .v6_xy_predictability import decide_v6p1


def load_summary(path):
    summary = json.loads(Path(path).read_text(encoding='utf-8'))
    if summary.get('status') != 'complete':
        raise ValueError(f'incomplete V6-P1 result: {path}')
    if summary.get('scene_count') != 754:
        raise ValueError(f'held-out V6-P1 result must contain 754 frames: {path}')
    return summary


def markdown_report(rows, decision):
    lines = [
        '# V6-P1 held-out summary',
        '',
        '| Seed | Model | F/F 3D Mod. | XY Oracle | Route AP | Delta | Recovery | '
        '3D Hard Delta | BEV Mod. Delta | Route rate |',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        for model in ('dxy', 'logistic'):
            result = row[model]
            recovery = result['recovery']
            recovery_text = 'n/a' if recovery is None else f'{100 * recovery:.2f}%'
            lines.append(
                f"| {row['seed']} | {model} | {row['f_f']['3d_moderate']:.4f} | "
                f"{row['xy_oracle']['3d_moderate']:.4f} | {result['3d_moderate']:.4f} | "
                f"{result['delta_3d_moderate']:+.4f} | {recovery_text} | "
                f"{result['delta_3d_hard']:+.4f} | "
                f"{result['delta_bev_moderate']:+.4f} | "
                f"{100 * result['routing_rate']:.2f}% |")
    lines.extend([
        '',
        f"Decision: **{decision['outcome']}**",
        '',
        'Primary model: Logistic Regression. Dxy is diagnostic only.',
    ])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description='Summarize two V6-P1 held-out seeds')
    parser.add_argument('--seed1024_summary', required=True)
    parser.add_argument('--seed2048_summary', required=True)
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = [
        load_summary(args.seed1024_summary),
        load_summary(args.seed2048_summary),
    ]
    if {row['seed'] for row in rows} != {1024, 2048}:
        raise ValueError('summaries must be exactly seeds 1024 and 2048')
    if len({row['split_sha256'] for row in rows}) != 1:
        raise ValueError('seed summaries do not share the same split')
    decision = decide_v6p1(rows)
    combined = {
        'status': 'complete',
        'split_sha256': rows[0]['split_sha256'],
        'decision': decision,
        'seeds': sorted(rows, key=lambda item: item['seed']),
    }
    write_json(output_dir / 'summary.json', combined)
    (output_dir / 'report.md').write_text(
        markdown_report(combined['seeds'], decision), encoding='utf-8')


if __name__ == '__main__':
    main()
