"""Aggregate the controlled V4 reruns for V3 local-diversity sampling.

The V3 adapter writes one row for every native StVD bin, while its structural
diagnostics describe the complete selected set of a frame/branch.  This tool
therefore deduplicates those values by (frame_id, branch_id), rather than
averaging the ten native-bin rows.
"""

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path


SEEDS = (1024, 2025, 3407)
METRIC_NAMES = (
    'delta_coverage', 'delta_collision', 'delta_dnn',
    'delta_ap_3d_moderate', 'delta_ap_3d_hard',
    'delta_ap_bev_moderate',
)
R40_HEADER = 'Car AP_R40@0.70, 0.70, 0.70:'
AP_LINE = re.compile(r'^(bev|3d)\s+AP:\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)\s*$')


def read_statistics(path):
    """Read nonempty JSONL records from a V3 run."""
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def validate_budget(rows):
    """Return a readable error for each broken native-bin budget invariant."""
    errors = []
    for row in rows:
        selected = int(row['selected_voxels'])
        target = int(row['target_voxels'])
        shortfall = int(row['shortfall'])
        if shortfall != 0 or selected != target:
            errors.append(
                f"{row['frame_id']}/{row['branch_id']}/bin{row['native_bin']}: "
                f'selected={selected} target={target} shortfall={shortfall}'
            )
    return errors


def branch_structure(rows):
    """Return one V3 structural diagnostic record per frame/branch.

    V3 repeats each branch's diagnostic values on ten native-bin rows.  Any
    inconsistency among duplicates is an invalid run, since the correct
    branch-level value cannot then be reconstructed unambiguously.
    """
    grouped = {}
    for row in rows:
        key = (str(row['frame_id']), int(row['branch_id']))
        metrics = {
            'coverage': float(row['coverage']),
            'collision_rate': float(row['collision_rate']),
            'dnn': float(row['dnn']),
        }
        if key in grouped and grouped[key] != metrics:
            raise ValueError(f'inconsistent duplicated branch diagnostics: {key}')
        grouped[key] = metrics
    return grouped


def _three_values(match):
    return tuple(float(match.group(index)) for index in (2, 3, 4))


def parse_r40_metrics(path):
    """Parse only the final Car AP_R40@0.70 3D/BEV block from evaluation.log."""
    lines = Path(path).read_text(encoding='utf-8', errors='replace').splitlines()
    header_indices = [index for index, line in enumerate(lines) if R40_HEADER in line]
    if not header_indices:
        raise ValueError(f'cannot find {R40_HEADER!r} in {path}')

    parsed = {}
    for line in lines[header_indices[-1] + 1:]:
        clean = line.split('INFO', 1)[-1].strip() if 'INFO' in line else line.strip()
        match = AP_LINE.match(clean)
        if match:
            easy, moderate, hard = _three_values(match)
            parsed[match.group(1)] = (easy, moderate, hard)
            if set(parsed) == {'bev', '3d'}:
                break
    if set(parsed) != {'bev', '3d'}:
        raise ValueError(f'incomplete Car R40 BEV/3D block in {path}')
    return {
        'bev_easy': parsed['bev'][0], 'bev_moderate': parsed['bev'][1], 'bev_hard': parsed['bev'][2],
        '3d_easy': parsed['3d'][0], '3d_moderate': parsed['3d'][1], '3d_hard': parsed['3d'][2],
    }


def mean_structure(rows):
    branches = branch_structure(rows)
    if not branches:
        raise ValueError('statistics has no frame/branch records')
    return {
        'branch_count': len(branches),
        'coverage_mean': statistics.mean(value['coverage'] for value in branches.values()),
        'collision_mean': statistics.mean(value['collision_rate'] for value in branches.values()),
        'dnn_mean': statistics.mean(value['dnn'] for value in branches.values()),
    }


def load_run(run_dir):
    run_dir = Path(run_dir)
    statistics_path = run_dir / 'voxel_statistics.jsonl'
    log_path = run_dir / 'evaluation.log'
    missing = [str(path) for path in (statistics_path, log_path) if not path.is_file()]
    if missing:
        raise ValueError(f'missing required file(s): {", ".join(missing)}')
    rows = read_statistics(statistics_path)
    errors = validate_budget(rows)
    if errors:
        raise ValueError('budget invariant failed: ' + '; '.join(errors[:5]))
    result = mean_structure(rows)
    result['ap'] = parse_r40_metrics(log_path)
    result['run_dir'] = str(run_dir)
    return result


def paired_summary(random_run, diversity_run):
    return {
        'delta_coverage': diversity_run['coverage_mean'] - random_run['coverage_mean'],
        'delta_collision': diversity_run['collision_mean'] - random_run['collision_mean'],
        'delta_dnn': diversity_run['dnn_mean'] - random_run['dnn_mean'],
        'delta_ap_3d_moderate': diversity_run['ap']['3d_moderate'] - random_run['ap']['3d_moderate'],
        'delta_ap_3d_hard': diversity_run['ap']['3d_hard'] - random_run['ap']['3d_hard'],
        'delta_ap_bev_moderate': diversity_run['ap']['bev_moderate'] - random_run['ap']['bev_moderate'],
    }


def mean_and_sample_std(values):
    return {
        'mean': statistics.mean(values),
        'sample_std': statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def decide(pairs):
    """Apply the pre-registered V4 engineering decision rule.

    It deliberately does not make a statistical-significance claim from three
    seeds.  Safeguards are judged across the group so one small adverse seed
    is visible but does not automatically override the primary paired gate.
    """
    structural = all(
        pair['delta_coverage'] > 0
        and pair['delta_collision'] < 0
        and pair['delta_dnn'] > 0
        for pair in pairs
    )
    ap_values = [pair['delta_ap_3d_moderate'] for pair in pairs]
    mean_ap = statistics.mean(ap_values)
    positive_ap = sum(value > 0 for value in ap_values)
    safeguard_means = {
        '3d_hard': statistics.mean(pair['delta_ap_3d_hard'] for pair in pairs),
        'bev_moderate': statistics.mean(pair['delta_ap_bev_moderate'] for pair in pairs),
    }
    safeguards_safe = all(value >= 0 for value in safeguard_means.values())
    if structural and positive_ap >= 2 and mean_ap >= 0.15 and safeguards_safe:
        return {
            'outcome': 'continue_to_five_seeds',
            'rationale': 'All structural directions hold; the +0.15 AP engineering gate is met (not a significance claim).',
            'positive_ap_seeds': positive_ap,
            'mean_ap_3d_moderate': mean_ap,
            'safeguard_mean_deltas': safeguard_means,
        }
    if structural:
        return {
            'outcome': 'stop_sampling_move_to_geometry_reliability',
            'rationale': 'Decorrelation is present but the AP engineering gate or safeguard check is not met.',
            'positive_ap_seeds': positive_ap,
            'mean_ap_3d_moderate': mean_ap,
            'safeguard_mean_deltas': safeguard_means,
        }
    return {
        'outcome': 'inspect_v3_implementation',
        'rationale': 'The intended structural change is not stable, so AP cannot be attributed to decorrelation.',
        'positive_ap_seeds': positive_ap,
        'mean_ap_3d_moderate': mean_ap,
        'safeguard_mean_deltas': safeguard_means,
    }


def parse_seed_dirs(values):
    result = {}
    for value in values:
        try:
            seed_text, run_dir = value.split('=', 1)
            seed = int(seed_text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(f'expected SEED=RUN_DIR, got {value!r}') from error
        if seed in result:
            raise argparse.ArgumentTypeError(f'duplicate seed {seed}')
        result[seed] = run_dir
    return result


def write_reports(summary, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'v4_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    pairs = summary['seed_pairs']
    with (output_dir / 'v4_seed_pairs.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['seed', *METRIC_NAMES])
        writer.writeheader()
        writer.writerows(pairs)
    lines = [
        '# V4 Paired Diversity Validation', '',
        'All figures are Diversity-0.1 minus Random-native-bin under the same seed.', '',
        '## Per-seed paired differences', '',
        '| Seed | ΔCoverage | ΔCollision | ΔDNN | Δ3D R40 Mod. | Δ3D R40 Hard | ΔBEV R40 Mod. |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for pair in pairs:
        lines.append(
            f"| {pair['seed']} | {pair['delta_coverage']:.6f} | {pair['delta_collision']:.6f} | "
            f"{pair['delta_dnn']:.6f} | {pair['delta_ap_3d_moderate']:.4f} | "
            f"{pair['delta_ap_3d_hard']:.4f} | {pair['delta_ap_bev_moderate']:.4f} |"
        )
    lines.extend(['', '## Mean ± sample standard deviation', ''])
    for name, aggregate in summary['paired_aggregates'].items():
        lines.append(f"- `{name}`: {aggregate['mean']:.6f} ± {aggregate['sample_std']:.6f}")
    decision = summary['decision']
    lines.extend(['', '## Decision', '', f"`{decision['outcome']}` — {decision['rationale']}"])
    (output_dir / 'v4_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_summary(stvd_dirs, random_dirs, diversity_dirs):
    expected = set(SEEDS)
    for name, paths in (('stvd', stvd_dirs), ('random', random_dirs), ('diversity', diversity_dirs)):
        if set(paths) != expected:
            raise ValueError(f'{name} must specify exactly seeds {sorted(expected)}, got {sorted(paths)}')
    loaded = {name: {} for name in ('stvd', 'random', 'diversity')}
    for name, paths in (('stvd', stvd_dirs), ('random', random_dirs), ('diversity', diversity_dirs)):
        for seed, run_dir in paths.items():
            loaded[name][seed] = load_run(run_dir)
    pairs = []
    for seed in SEEDS:
        pair = {'seed': seed, **paired_summary(loaded['random'][seed], loaded['diversity'][seed])}
        pairs.append(pair)
    return {
        'seeds': list(SEEDS),
        'runs': loaded,
        'seed_pairs': pairs,
        'paired_aggregates': {
            name: mean_and_sample_std([pair[name] for pair in pairs]) for name in METRIC_NAMES
        },
        'decision': decide(pairs),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description='V4 paired validation for V3 Diversity-0.1.')
    parser.add_argument('--stvd', nargs='+', required=True, metavar='SEED=RUN_DIR')
    parser.add_argument('--random', nargs='+', required=True, metavar='SEED=RUN_DIR')
    parser.add_argument('--diversity', nargs='+', required=True, metavar='SEED=RUN_DIR')
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args(argv)
    try:
        summary = build_summary(
            parse_seed_dirs(args.stvd), parse_seed_dirs(args.random), parse_seed_dirs(args.diversity)
        )
        write_reports(summary, args.output_dir)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        parser.error(str(error))
    print(f"V4 summary written to {Path(args.output_dir) / 'v4_report.md'}")
    print(f"Decision: {summary['decision']['outcome']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
