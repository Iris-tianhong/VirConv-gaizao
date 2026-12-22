import json
import tempfile
import unittest
from pathlib import Path

from .summarize_diversity_v4 import (
    branch_structure,
    build_summary,
    decide,
    parse_r40_metrics,
    validate_budget,
)


def make_row(native_bin, coverage=0.8, collision=0.2, dnn=0.15):
    return {
        'frame_id': '000001', 'branch_id': 0, 'native_bin': native_bin,
        'selected_voxels': 10, 'target_voxels': 10, 'shortfall': 0,
        'coverage': coverage, 'collision_rate': collision, 'dnn': dnn,
    }


def log_text(bev_moderate, d3_moderate, d3_hard):
    return '\n'.join([
        '2026 INFO Car AP_R40@0.70, 0.70, 0.70:',
        f'2026 INFO bev  AP:96.0000, {bev_moderate:.4f}, 91.0000',
        f'2026 INFO 3d   AP:95.0000, {d3_moderate:.4f}, {d3_hard:.4f}',
        '2026 INFO Car AP_R40@0.70, 0.50, 0.50:',
        '2026 INFO 3d   AP:99.0000, 99.0000, 99.0000',
        '',
    ])


class V4SummaryTests(unittest.TestCase):
    def test_validate_budget_reports_only_invalid_native_bin_rows(self):
        rows = [make_row(index) for index in range(10)]
        rows[3]['selected_voxels'] = 9
        rows[3]['target_voxels'] = 10
        self.assertEqual(
            validate_budget(rows),
            ['000001/0/bin3: selected=9 target=10 shortfall=0'],
        )

    def test_branch_structure_deduplicates_native_bin_rows(self):
        structure = branch_structure([make_row(index) for index in range(10)])
        self.assertEqual(len(structure), 1)
        self.assertEqual(structure[('000001', 0)]['coverage'], 0.8)

    def test_branch_structure_rejects_inconsistent_duplicate_metrics(self):
        rows = [make_row(index) for index in range(10)]
        rows[-1]['dnn'] = 0.99
        with self.assertRaisesRegex(ValueError, 'inconsistent duplicated'):
            branch_structure(rows)

    def test_parse_r40_reads_car_3d_and_bev_moderate(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'evaluation.log'
            path.write_text(log_text(93.5779, 88.3725, 87.7794), encoding='utf-8')
            metrics = parse_r40_metrics(path)
        self.assertEqual(metrics['3d_moderate'], 88.3725)
        self.assertEqual(metrics['3d_hard'], 87.7794)
        self.assertEqual(metrics['bev_moderate'], 93.5779)

    def test_decision_requires_structure_primary_ap_and_safeguards(self):
        pairs = [
            {'delta_coverage': .1, 'delta_collision': -.1, 'delta_dnn': .01,
             'delta_ap_3d_moderate': value, 'delta_ap_3d_hard': .01, 'delta_ap_bev_moderate': .01}
            for value in (.20, .16, .10)
        ]
        self.assertEqual(decide(pairs)['outcome'], 'continue_to_five_seeds')
        pairs[0]['delta_ap_bev_moderate'] = -.20
        self.assertEqual(decide(pairs)['outcome'], 'stop_sampling_move_to_geometry_reliability')

    def test_build_summary_requires_all_three_fixed_seeds(self):
        with self.assertRaisesRegex(ValueError, 'exactly seeds'):
            build_summary({1024: 'x'}, {1024: 'x'}, {1024: 'x'})

    def test_build_summary_pairs_diversity_minus_random(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directories = {'stvd': {}, 'random': {}, 'diversity': {}}
            for seed in (1024, 2025, 3407):
                for method, coverage, collision, dnn, ap in (
                    ('stvd', 0.0, 0.0, 0.0, 88.0),
                    ('random', .80, .20, .15, 88.2),
                    ('diversity', .90, .10, .20, 88.4),
                ):
                    run_dir = root / f'{method}_{seed}'
                    run_dir.mkdir()
                    rows = [make_row(index, coverage, collision, dnn) for index in range(10)]
                    (run_dir / 'voxel_statistics.jsonl').write_text(
                        ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8'
                    )
                    (run_dir / 'evaluation.log').write_text(log_text(93.5, ap, 87.5), encoding='utf-8')
                    directories[method][seed] = str(run_dir)
            summary = build_summary(**{
                'stvd_dirs': directories['stvd'],
                'random_dirs': directories['random'],
                'diversity_dirs': directories['diversity'],
            })
        self.assertAlmostEqual(summary['seed_pairs'][0]['delta_coverage'], .10)
        self.assertAlmostEqual(summary['seed_pairs'][0]['delta_collision'], -.10)
        self.assertAlmostEqual(summary['seed_pairs'][0]['delta_dnn'], .05)
        self.assertAlmostEqual(summary['seed_pairs'][0]['delta_ap_3d_moderate'], .20)


if __name__ == '__main__':
    unittest.main()
