"""Validate and summarize the two frozen full V6-CS seed runs."""

import argparse
import csv
import json
from pathlib import Path

from .v6_component_soft_oracle import decide_cross_seed
from .v6_quick_oracle import write_json


def parse_args():
    parser = argparse.ArgumentParser(description='Summarize V6-CS seeds 1024 and 2048')
    parser.add_argument('--seed1024_dir', required=True)
    parser.add_argument('--seed2048_dir', required=True)
    parser.add_argument('--output_dir', required=True)
    return parser.parse_args()


def read_json(path):
    with Path(path).open('r', encoding='utf-8') as stream:
        return json.load(stream)


def validate_hash_records(left, right):
    for record in (left, right):
        if record.get('before') != record.get('after'):
            raise ValueError('source hash changed within a seed run')
    if left.get('before') != right.get('before'):
        raise ValueError('cross-seed source/checkpoint/config hash mismatch')
    return True


def comparison_rows(summaries):
    rows = []
    for summary in sorted(summaries, key=lambda item: item['seed']):
        for row in summary['detection_rows']:
            rows.append({
                'seed': summary['seed'],
                'variant': row['variant'],
                'method': row['method'],
                '3d_easy': row['3d_easy'],
                '3d_moderate': row['3d_moderate'],
                '3d_hard': row['3d_hard'],
                'bev_moderate': row['bev_moderate'],
                'delta_3d_moderate': row['delta_3d_moderate'],
            })
    return rows


def render_report(summaries, decision):
    lines = [
        '# V6-CS Cross-seed Summary',
        '',
        f"- Headroom: {decision['headroom']}",
        f"- Component scope: {decision['component_scope']}",
        f"- Routing form: {decision['routing_form']}",
        '',
        '## Detection',
        '',
        '| Seed | Method | 3D Mod. | Delta 3D Mod. |',
        '|---:|---|---:|---:|',
    ]
    for row in comparison_rows(summaries):
        lines.append(
            f"| {row['seed']} | {row['method']} | {row['3d_moderate']:.4f} | "
            f"{row['delta_3d_moderate']:+.4f} |"
        )
    lines += [
        '',
        '## All-slice mechanism',
        '',
        '| Seed | Oracle | Delta IoU | N up 0.7 | N down 0.7 |',
        '|---:|---|---:|---:|---:|',
    ]
    for summary in sorted(summaries, key=lambda item: item['seed']):
        for oracle, row in summary['proposal_all'].items():
            lines.append(
                f"| {summary['seed']} | {oracle} | {row['delta_iou_oracle']:.6f} | "
                f"{row['n_up_0_7']} | {row['n_down_0_7']} |"
            )
    lines += ['', '## Soft interior alpha', '']
    for summary in sorted(summaries, key=lambda item: item['seed']):
        lines.append(
            f"- Seed {summary['seed']}: {summary['soft_alpha_all']['r_interior']:.6f}"
        )
    lines.append('')
    return '\n'.join(lines)


def main():
    args = parse_args()
    seed_dirs = [Path(args.seed1024_dir), Path(args.seed2048_dir)]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    summaries = [read_json(directory / 'summary.json') for directory in seed_dirs]
    hash_records = [read_json(directory / 'source_hashes.json') for directory in seed_dirs]
    validate_hash_records(hash_records[0], hash_records[1])
    decision = decide_cross_seed(summaries)
    rows = comparison_rows(summaries)
    output = {
        'status': 'complete',
        'seeds': [1024, 2048],
        'decision': decision,
        'seed_summaries': summaries,
    }
    write_json(output_dir / 'cross_seed_summary.json', output)
    with (output_dir / 'detection_comparison.csv').open(
        'w', newline='', encoding='utf-8-sig'
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / 'report.md').write_text(
        render_report(summaries, decision), encoding='utf-8'
    )


if __name__ == '__main__':
    main()
