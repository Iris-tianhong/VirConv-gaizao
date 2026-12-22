import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from .v6_component_soft_oracle import (
    ALPHAS,
    alpha_sufficient,
    decide_cross_seed,
    finalize_alpha_sufficient,
    finalize_oracle_sufficient,
    interpolate_physical_boxes,
    oracle_sufficient,
    replace_component,
    representative_proposal_indices,
    select_soft_boxes,
)
from .run_v6_component_soft_oracle import validate_args
from .summarize_v6_component_soft import validate_hash_records


class V6ComponentSoftOracleTests(unittest.TestCase):
    def setUp(self):
        self.f = np.array([[1, 2, 3, 4, 5, 6, .7]], dtype=np.float64)
        self.p = np.array([[11, 12, 13, 14, 15, 16, -.8]], dtype=np.float64)

    def test_component_indices_are_physical_box_groups(self):
        expected = {
            'xy': [11, 12, 3, 4, 5, 6, .7],
            'vertical': [1, 2, 13, 4, 5, 16, .7],
            'lw': [1, 2, 3, 14, 15, 6, .7],
            'yaw': [1, 2, 3, 4, 5, 6, -.8],
        }
        for component, row in expected.items():
            np.testing.assert_allclose(replace_component(self.f, self.p, component)[0], row)

    def test_component_replacement_does_not_mutate_inputs(self):
        f_before, p_before = self.f.copy(), self.p.copy()
        replace_component(self.f, self.p, 'vertical')
        np.testing.assert_array_equal(self.f, f_before)
        np.testing.assert_array_equal(self.p, p_before)

    def test_soft_yaw_uses_shortest_circular_path(self):
        p = np.array([[0, 0, 0, 1, 1, 1, math.radians(179)]], dtype=np.float64)
        f = np.array([[2, 2, 2, 3, 3, 3, math.radians(-179)]], dtype=np.float64)
        middle = interpolate_physical_boxes(p, f, .5)[0]
        np.testing.assert_allclose(middle[:6], [1, 1, 1, 2, 2, 2])
        self.assertAlmostEqual(abs(middle[6]), math.pi, places=10)

    def test_soft_endpoints_are_exact_copies(self):
        p = np.array([[1e8, .2, .3, 1.1, 1.2, 1.3, 3.13]], dtype=np.float32)
        f = np.array([[1.0, .8, .7, 2.1, 2.2, 2.3, -3.13]], dtype=np.float32)
        np.testing.assert_array_equal(interpolate_physical_boxes(p, f, 0), p)
        np.testing.assert_array_equal(interpolate_physical_boxes(p, f, 1), f)

    def test_soft_selection_prefers_largest_alpha_on_tie_and_f_for_unmatched(self):
        boxes_f = np.repeat(self.f, 2, axis=0)
        candidates = np.stack([
            interpolate_physical_boxes(np.repeat(self.p, 2, axis=0), boxes_f, alpha)
            for alpha in ALPHAS
        ], axis=1)
        candidate_ious = np.array([
            [.5, .7, .7, .7, .6],
            [.9, .8, .7, .6, .5],
        ])
        selected, alpha_indices, selected_iou = select_soft_boxes(
            boxes_f, candidates, candidate_ious, np.array([0, -1]))
        self.assertEqual(alpha_indices.tolist(), [3, 4])
        np.testing.assert_allclose(selected[1], boxes_f[1])
        np.testing.assert_allclose(selected_iou, [.7, .5])

    def test_soft_selection_dominates_endpoints(self):
        candidates = np.stack([
            interpolate_physical_boxes(self.p, self.f, alpha) for alpha in ALPHAS
        ], axis=1)
        _, _, selected_iou = select_soft_boxes(
            self.f, candidates, np.array([[.8, .85, .9, .88, .82]]), np.array([0]))
        self.assertGreaterEqual(selected_iou[0], .8)
        self.assertGreaterEqual(selected_iou[0], .82)

    def test_representative_proposal_uses_initial_iou_then_smallest_id(self):
        indices = representative_proposal_indices(
            gt_index=np.array([2, 2, 1, 1, -1]),
            initial_iou=np.array([.70, .80, .75, .75, .99]),
            proposal_ids=np.array([3, 7, 9, 4, 1]),
        )
        np.testing.assert_array_equal(indices, [3, 1])

    def test_oracle_statistics_are_proposal_level(self):
        sufficient = oracle_sufficient(
            np.array([.69, .72, .50]), np.array([.71, .72, .60]))
        row = finalize_oracle_sufficient(sufficient)
        self.assertEqual(row['count'], 3)
        self.assertAlmostEqual(row['selection_rate'], 2 / 3)
        self.assertAlmostEqual(row['mean_selected_gain'], .06)
        self.assertAlmostEqual(row['delta_iou_oracle'], .04)
        self.assertEqual(row['n_up_0_7'], 1)
        self.assertEqual(row['n_down_0_7'], 0)

    def test_alpha_statistics_report_interior_ratio(self):
        row = finalize_alpha_sufficient(alpha_sufficient(np.array([0, 1, 2, 3, 4, 4])))
        self.assertEqual(row['count'], 6)
        self.assertEqual(row['counts'], [1, 1, 1, 1, 2])
        self.assertAlmostEqual(row['r_interior'], .5)

    @staticmethod
    def seed_summary(seed, hard, soft, vertical, r_interior=.2,
                     vertical_iou=.02, best_iou=.02, vertical_up=10, best_up=10):
        return {
            'status': 'complete',
            'scene_count': 3769,
            'seed': seed,
            'deltas_3d_moderate': {
                'xy': .1, 'vertical': vertical, 'lw': .2, 'yaw': .05,
                'whole_hard': hard, 'whole_soft': soft,
            },
            'proposal_all': {
                'xy': {'delta_iou_oracle': .005, 'n_up_0_7': 2},
                'vertical': {'delta_iou_oracle': vertical_iou, 'n_up_0_7': vertical_up},
                'lw': {'delta_iou_oracle': best_iou, 'n_up_0_7': best_up},
                'yaw': {'delta_iou_oracle': .002, 'n_up_0_7': 1},
                'whole_hard': {'delta_iou_oracle': .025, 'n_up_0_7': 12},
                'whole_soft': {'delta_iou_oracle': .030, 'n_up_0_7': 14},
            },
            'soft_alpha_all': {'r_interior': r_interior},
        }

    def test_cross_seed_strong_vertical_continuous(self):
        summaries = [
            self.seed_summary(1024, 1.8, 2.1, 1.2),
            self.seed_summary(2048, 1.0, 1.3, .7),
        ]
        decision = decide_cross_seed(summaries)
        self.assertEqual(decision['headroom'], 'strong_go_confirmed')
        self.assertEqual(decision['component_scope'], 'vertical_routing_candidate')
        self.assertEqual(decision['routing_form'], 'continuous_routing_candidate')

    def test_cross_seed_weak_four_task_hard(self):
        summaries = [
            self.seed_summary(1024, .4, .45, .1, r_interior=.05),
            self.seed_summary(2048, .3, .31, .1, r_interior=.05),
        ]
        decision = decide_cross_seed(summaries)
        self.assertEqual(decision['headroom'], 'weak_go_confirmed')
        self.assertEqual(decision['component_scope'], 'four_task_routing_candidate')
        self.assertEqual(decision['routing_form'], 'hard_routing_candidate')

    def test_cross_seed_disagreement_requires_third_seed(self):
        summaries = [
            self.seed_summary(1024, .6, .8, .3),
            self.seed_summary(2048, .1, .4, .1),
        ]
        decision = decide_cross_seed(summaries)
        self.assertEqual(decision['headroom'], 'third_seed_required')
        self.assertEqual(decision['component_scope'], 'deferred')
        self.assertEqual(decision['routing_form'], 'deferred')

    def test_cross_seed_both_below_threshold_stop_and_audit(self):
        decision = decide_cross_seed([
            self.seed_summary(1024, .10, .15, .05),
            self.seed_summary(2048, .19, .18, .04),
        ])
        self.assertEqual(decision['headroom'], 'stop_and_audit')
        self.assertEqual(decision['component_scope'], 'deferred')

    def test_vertical_scope_requires_ninety_percent_mechanism_support(self):
        decision = decide_cross_seed([
            self.seed_summary(
                1024, 1.0, 1.05, .7, vertical_iou=.017, best_iou=.02,
                vertical_up=10, best_up=10),
            self.seed_summary(
                2048, 1.0, 1.05, .7, vertical_iou=.017, best_iou=.02,
                vertical_up=10, best_up=10),
        ])
        self.assertEqual(decision['headroom'], 'strong_go_confirmed')
        self.assertEqual(decision['component_scope'], 'four_task_routing_candidate')

    def test_cross_seed_rejects_smoke_or_wrong_seeds(self):
        with self.assertRaisesRegex(ValueError, 'full seed'):
            decide_cross_seed([
                self.seed_summary(1024, .6, .8, .3),
                {**self.seed_summary(999, .6, .8, .3), 'scene_count': 32},
            ])

    def test_runner_arguments_are_frozen(self):
        validate_args(SimpleNamespace(
            seed=1024, batch_size=1, workers=0, max_samples=3, match_iou=.6))
        for invalid in (
            SimpleNamespace(seed=7, batch_size=1, workers=0, max_samples=3, match_iou=.6),
            SimpleNamespace(seed=1024, batch_size=2, workers=0, max_samples=3, match_iou=.6),
            SimpleNamespace(seed=1024, batch_size=1, workers=1, max_samples=3, match_iou=.6),
            SimpleNamespace(seed=1024, batch_size=1, workers=0, max_samples=-1, match_iou=.6),
            SimpleNamespace(seed=1024, batch_size=1, workers=0, max_samples=3, match_iou=.5),
        ):
            with self.assertRaises(ValueError):
                validate_args(invalid)

    def test_runner_routes_every_derived_variant_with_fusion_scores(self):
        source = Path('tools/experiments/run_v6_component_soft_oracle.py').read_text(
            encoding='utf-8')
        self.assertGreaterEqual(source.count("payload['scores_f']"), 3)
        self.assertNotIn("payload['scores_p']", source)
        self.assertNotIn("payload['scores_pi']", source)
        self.assertIn('torch.cat([candidate_arrays[name]', source)

    def test_cross_seed_hash_validation_requires_frozen_identical_sources(self):
        record = {'before': {'model.py': 'abc'}, 'after': {'model.py': 'abc'}}
        validate_hash_records(record, record)
        with self.assertRaisesRegex(ValueError, 'hash'):
            validate_hash_records(
                record, {'before': {'model.py': 'xyz'}, 'after': {'model.py': 'xyz'}})


if __name__ == '__main__':
    unittest.main()
