"""Parse E0-E7 multi-seed logs / metrics.jsonl and summarize 3D AP_R40 & BEV AP_R40 (mean +/- std)."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


AP_R40_BLOCK_RE = re.compile(
    r'(Car|Pedestrian|Cyclist)\s+AP_R40@[\d.,\s]+:\s*'
    r'bbox\s+AP:\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)\s*'
    r'bev\s+AP:\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)\s*'
    r'3d\s+AP:\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)',
    re.MULTILINE,
)


def parse_metrics_from_stage_dir(stage_dir: Path, select='best'):
    """
    Extract per-class 3D AP_R40 and BEV AP_R40 (easy, moderate, hard) from a run directory.
    Supports both scheduled_eval's metrics.jsonl and train/eval text logs.
    """
    records = []

    jsonl_path = stage_dir / 'metrics.jsonl'
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            m = row.get('metrics', {})
            parsed = {'epoch': row.get('epoch', -1), 'classes': {}}
            for cls in ('Car', 'Pedestrian', 'Cyclist'):
                key_mod = f'{cls}_3d/moderate_R40'
                if key_mod in m:
                    parsed['classes'][cls] = {
                        '3d_easy': float(m[f'{cls}_3d/easy_R40']),
                        '3d_mod': float(m[f'{cls}_3d/moderate_R40']),
                        '3d_hard': float(m[f'{cls}_3d/hard_R40']),
                        'bev_easy': float(m[f'{cls}_bev/easy_R40']),
                        'bev_mod': float(m[f'{cls}_bev/moderate_R40']),
                        'bev_hard': float(m[f'{cls}_bev/hard_R40']),
                    }
            if parsed['classes']:
                records.append(parsed)

    if not records:
        log_files = sorted(stage_dir.rglob('log_*.txt')) + sorted(stage_dir.rglob('train.log'))
        for lf in log_files:
            text = lf.read_text(encoding='utf-8', errors='ignore')
            # Group blocks per evaluation pass
            matches = list(AP_R40_BLOCK_RE.finditer(text))
            cur = {'epoch': len(records) + 1, 'classes': {}}
            for match in matches:
                cls = match.group(1)
                if cls in cur['classes']:
                    records.append(cur)
                    cur = {'epoch': len(records) + 1, 'classes': {}}
                cur['classes'][cls] = {
                    'bev_easy': float(match.group(5)),
                    'bev_mod': float(match.group(6)),
                    'bev_hard': float(match.group(7)),
                    '3d_easy': float(match.group(8)),
                    '3d_mod': float(match.group(9)),
                    '3d_hard': float(match.group(10)),
                }
            if cur['classes']:
                records.append(cur)

    if not records:
        return None

    if select == 'last':
        return records[-1]['classes']

    # Default 'best': pick evaluation epoch with highest Car 3d_mod (or mean 3d_mod across present classes)
    def _score(rec):
        if 'Car' in rec['classes']:
            return rec['classes']['Car']['3d_mod']
        return float(np.mean([v['3d_mod'] for v in rec['classes'].values()]))

    best_rec = max(records, key=_score)
    return best_rec['classes']


def format_mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 1:
        return f'{arr[0]:.2f} +/- 0.00'
    return f'{arr.mean():.2f} +/- {arr.std(ddof=0):.2f}'


def summarize_ablation(ablation_dir: Path, select='best', out_csv: Path = None):
    if not ablation_dir.is_dir():
        raise FileNotFoundError(f'Ablation directory does not exist: {ablation_dir}')

    exp_dirs = sorted([d for d in ablation_dir.iterdir() if d.is_dir()])
    rows_for_csv = []
    markdown_lines = [
        f'# Fusion Ablation Summary (`{ablation_dir.as_posix()}`, selection=`{select}`)',
        '',
        '| Exp | Stage | Class | Seeds | 3D Easy (R40) | 3D Mod (R40) | 3D Hard (R40) | BEV Easy (R40) | BEV Mod (R40) | BEV Hard (R40) |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]

    for exp_dir in exp_dirs:
        exp_name = exp_dir.name
        seed_dirs = sorted([d for d in exp_dir.iterdir() if d.is_dir() and d.name.startswith('seed_')])
        if not seed_dirs:
            continue

        for stage_name in ('main', 'finetune_no_gts'):
            per_class_runs = {}
            for sd in seed_dirs:
                st_dir = sd / stage_name
                if not st_dir.is_dir():
                    # Also support flat seed dir without main/ subfolder
                    if stage_name == 'main':
                        st_dir = sd
                    else:
                        continue
                parsed = parse_metrics_from_stage_dir(st_dir, select=select)
                if not parsed:
                    continue
                for cls, metrics in parsed.items():
                    per_class_runs.setdefault(cls, []).append(metrics)

            for cls in ('Car', 'Pedestrian', 'Cyclist'):
                runs = per_class_runs.get(cls, [])
                if not runs:
                    continue
                n_seeds = len(runs)
                cols = {k: [r[k] for r in runs] for k in ('3d_easy', '3d_mod', '3d_hard', 'bev_easy', 'bev_mod', 'bev_hard')}
                markdown_lines.append(
                    f"| {exp_name} | {stage_name} | {cls} | {n_seeds} | "
                    f"{format_mean_std(cols['3d_easy'])} | {format_mean_std(cols['3d_mod'])} | {format_mean_std(cols['3d_hard'])} | "
                    f"{format_mean_std(cols['bev_easy'])} | {format_mean_std(cols['bev_mod'])} | {format_mean_std(cols['bev_hard'])} |"
                )
                csv_row = {
                    'exp': exp_name,
                    'stage': stage_name,
                    'class': cls,
                    'num_seeds': n_seeds,
                }
                for k, vals in cols.items():
                    arr = np.asarray(vals, dtype=np.float64)
                    csv_row[f'{k}_mean'] = round(float(arr.mean()), 4)
                    csv_row[f'{k}_std'] = round(float(arr.std(ddof=0)), 4)
                rows_for_csv.append(csv_row)

    summary_md = '\n'.join(markdown_lines) + '\n'
    print(summary_md, flush=True)

    md_path = ablation_dir / 'summary_ablation.md'
    md_path.write_text(summary_md, encoding='utf-8')

    csv_target = out_csv or (ablation_dir / 'summary_ablation.csv')
    if rows_for_csv:
        with open(csv_target, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_for_csv[0].keys()))
            writer.writeheader()
            writer.writerows(rows_for_csv)
    return summary_md, rows_for_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ablation-dir', type=Path, required=True,
                        help='Directory containing E0_baseline/, E1_L1/, ... with seed_*/ logs')
    parser.add_argument('--select', choices=['best', 'last'], default='best',
                        help='Select best validation epoch or last evaluated epoch per seed')
    parser.add_argument('--out-csv', type=Path, default=None)
    args = parser.parse_args()
    summarize_ablation(args.ablation_dir, select=args.select, out_csv=args.out_csv)


if __name__ == '__main__':
    main()
