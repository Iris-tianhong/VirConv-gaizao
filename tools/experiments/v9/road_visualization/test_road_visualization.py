"""Regression checks for holdout isolation, CSV accounting and headless plots."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .. import road_completion_r1_holdout as r1
from .. import road_completion_r1_extreme_sparse as r1e
from .. import test_road_completion_r1_holdout as r1_test
from .. import test_road_completion_r1_extreme_sparse as r1e_test
from .geometry_analysis import analyze, load_experiment
from .render_cases import geometry_rows, reconstruct_fold, render
from .select_cases import select_cases
from .summarize_visualization import error_summary, read_csv, write_csv


def make_case(road, extreme=False):
    module = r1e if extreme else r1
    rows, _ = module.evaluate_frame('000001', road)
    first = rows[0]
    refs = [r for r in rows if (r['patch_x'], r['patch_y'], r['holdout_index'])
            == (first['patch_x'], first['patch_y'], first['holdout_index'])]
    return dict(category='test', experiment='R1-E' if extreme else 'R1', frame_id='000001',
                patch_x=first['patch_x'], patch_y=first['patch_y'], holdout_index=first['holdout_index'],
                point_count=first.get('patch_point_count', first.get('target_point_count')),
                holdout_x_m=first['holdout_x_m'], holdout_y_m=first['holdout_y_m'], holdout_z_m=first['holdout_z_m'],
                expected_ground_source='ground_mask',
                expected_predictions_json=json.dumps({r['method']: {
                    'valid': r['valid'], 'predicted_z_m': r['predicted_z_m'] if r['valid'] else None,
                    'absolute_error_m': r['absolute_error_m'] if r['valid'] else None} for r in refs}))


class RoadVisualizationTest(unittest.TestCase):
    def test_reconstruct_matches_both_original_protocols_and_chain_length(self):
        for extreme, road in [(False, r1_test.RealDistanceHoldoutTest.synthetic_road()),
                              (True, r1e_test.ExtremeSparseDiagnosticTest.synthetic_road())]:
            case = make_case(road, extreme)
            scene = reconstruct_fold(road, case)
            self.assertEqual(len(scene['inputs']), int(case['point_count']) - 1)
            self.assertTrue(all(r['valid'] for r in scene['checks']))
            # First pair at 30/35m, target at 40m: cumulative 2, immediate 1.
            guided = next(r for r in scene['checks'] if r['method'] in ('similarity_guided', 'recursive_r05'))
            self.assertEqual(guided['chain_length_patches'], 2)
            self.assertEqual(guided['source_target_distance_m'], 5.)

    def test_hidden_height_does_not_affect_its_prediction(self):
        road = r1_test.RealDistanceHoldoutTest.synthetic_road()
        case = make_case(road)
        scene = reconstruct_fold(road, case)
        changed = road.copy()
        index = np.flatnonzero(np.all(changed == scene['holdout'], axis=1))[0]
        changed[index, 2] += 100.
        other = make_case(changed)
        after = reconstruct_fold(changed, other)
        for method in ('sparse_fit', 'neighbor', 'similarity_guided'):
            np.testing.assert_allclose(scene['models'][method]['coefficients'], after['models'][method]['coefficients'])

    def test_mismatched_csv_prediction_is_rejected(self):
        road = r1_test.RealDistanceHoldoutTest.synthetic_road()
        case = make_case(road)
        refs = json.loads(case['expected_predictions_json'])
        refs['neighbor']['predicted_z_m'] += .1
        case['expected_predictions_json'] = json.dumps(refs)
        with self.assertRaisesRegex(ValueError, 'prediction differs'):
            reconstruct_fold(road, case)

    def test_extreme_target_has_no_target_normal(self):
        road = r1e_test.ExtremeSparseDiagnosticTest.synthetic_road()
        scene = reconstruct_fold(road, make_case(road, True))
        self.assertFalse(any(r['pair_type'].startswith('target') for r in geometry_rows(scene)))

    def test_unavailable_is_not_zero_error(self):
        stats = error_summary([{'height_mae_m': float('nan'), 'valid': False}])
        self.assertEqual(stats['invalid_rate'], 1.)
        self.assertIsNone(stats['mean_mae_m'])
        self.assertIsNone(stats['failure_rate_on_valid'])

    def test_analysis_and_case_selection_are_patch_level_and_deterministic(self):
        with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as temporary:
            root = Path(temporary)
            for name, module, road in [('r1', r1, r1_test.RealDistanceHoldoutTest.synthetic_road()),
                                        ('r1e', r1e, r1e_test.ExtremeSparseDiagnosticTest.synthetic_road())]:
                rows, coverage = module.evaluate_frame('000001', road)
                patches = module.aggregate_patches(rows)
                summary = module.summarize(patches, module.merge_coverage([coverage]))
                summary.update(regularization=2., ground_sources={'ground_mask': 1})
                module.write_outputs(root / name, rows, patches, summary)
            result = analyze(root / 'r1', root / 'r1e', root / 'analysis')
            patches = read_csv(root / 'analysis' / 'similarity_vs_error.csv')
            self.assertEqual(len(patches), sum(len(read_csv(root / n / 'per_patch.csv')) for n in ('r1', 'r1e')))
            self.assertTrue(all(not np.isfinite(float(p['chain_length_patches'])) for p in patches))
            all_p, all_f, all_s = [], {}, {}
            for name, experiment in [('r1', 'R1'), ('r1e', 'R1-E')]:
                p, f, s = load_experiment(root / name, experiment)
                all_p.extend(p); all_f.update(f); all_s[experiment] = s
            self.assertEqual(select_cases(all_p, all_f, all_s), select_cases(all_p, all_f, all_s))
            self.assertTrue(result['selection']['missing_by_category'])
            for image in ('similarity_error.png', 'propagation_error.png', 'coverage.png'):
                self.assertGreater((root / 'analysis' / image).stat().st_size, 1000)

    def test_render_from_binary_and_mask_produces_verified_artifacts(self):
        with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as temporary:
            root = Path(temporary); (root / 'bins').mkdir(); (root / 'masks').mkdir()
            road = r1_test.RealDistanceHoldoutTest.synthetic_road().astype(np.float32).astype(np.float64)
            raw = np.column_stack((road, np.ones(len(road)))).astype(np.float32)
            raw.tofile(str(root / 'bins' / '000001.bin'))
            np.savez(str(root / 'masks' / '000001.npz'), ground_mask=np.ones(len(road), dtype=bool))
            write_csv(root / 'cases.csv', [make_case(road)])
            summary = render(root / 'bins', root / 'masks', root / 'cases.csv', root / 'figures')
            self.assertEqual(summary['rendered_count'], 1)
            images = list((root / 'figures').glob('*/*.png'))
            self.assertEqual(len(images), 5)
            self.assertGreater((root / 'figures' / 'selected_propagation_error.png').stat().st_size, 1000)
            self.assertTrue(all(p.stat().st_size > 1000 for p in images))
            self.assertEqual(len(read_csv(root / 'figures' / 'reconstruction_checks.csv')), 3)


if __name__ == '__main__':
    unittest.main()
