import unittest

import numpy as np

from .v6_xy_predictability import (
    FEATURE_NAMES,
    build_features,
    build_policy_targets,
    candidate_thresholds,
    choose_calibration_candidate,
    decide_v6p1,
    inference_scores,
    make_frame_split,
    policy_features,
    route_mask,
)
from .v6_xy_route_eval import routed_boxes


class V6XYPredictabilityTests(unittest.TestCase):
    def test_split_is_exact_deterministic_and_disjoint(self):
        frame_ids = [f'{index:06d}' for index in range(3769)]
        left = make_frame_split(frame_ids)
        right = make_frame_split(list(reversed(frame_ids)))
        self.assertEqual(left, right)
        self.assertEqual(len(left['explore_train']), 2261)
        self.assertEqual(len(left['calibration']), 754)
        self.assertEqual(len(left['held_out']), 754)
        all_ids = left['explore_train'] + left['calibration'] + left['held_out']
        self.assertEqual(len(set(all_ids)), 3769)
        self.assertEqual(len(left['sha256']), 64)

    def test_features_use_fusion_radial_direction_and_fixed_order(self):
        boxes_f = np.array([[3, 4, 0, 4, 2, 1, 0]], dtype=np.float64)
        boxes_p = np.array([[2, 6, 0, 4, 2, 1, 0]], dtype=np.float64)
        features = build_features(boxes_f, boxes_p, np.array([.8]), np.array([2.5]))
        self.assertEqual(FEATURE_NAMES, (
            'dx', 'dy', 'dxy', 'delta_radial', 'delta_tangential',
            'distance', 'fusion_score', 'proposal_score'))
        np.testing.assert_allclose(
            features[0], [1, -2, np.sqrt(5), -.9999998, -2.0, 5, .8, 2.5],
            atol=1e-6,
        )

    def test_policy_target_uses_all_valid_proposals_but_gain_only_matched(self):
        valid = np.array([True, True, True, False])
        matched = np.array([True, True, False, False])
        gain = np.array([.01, -.02, np.nan, np.nan])
        labels, stored_gain = build_policy_targets(valid, matched, gain)
        np.testing.assert_array_equal(labels, [1, 0, 0, 0])
        self.assertTrue(np.isnan(stored_gain[2:]).all())

    def test_inference_score_is_normalized_exactly_once(self):
        raw = np.array([0.0, 2.0])
        np.testing.assert_allclose(inference_scores(raw, False), [0.5, 0.88079708])
        np.testing.assert_array_equal(inference_scores(raw, True), raw)

    def test_policy_features_sanitize_only_invalid_padding(self):
        features = np.ones((1, 2, len(FEATURE_NAMES)))
        features[0, 1] = np.nan
        safe = policy_features(features, np.array([[True, False]]))
        np.testing.assert_array_equal(safe[0, 0], 1.0)
        np.testing.assert_array_equal(safe[0, 1], 0.0)

    def test_thresholds_use_101_quantiles_and_explicit_extremes(self):
        thresholds = candidate_thresholds(np.arange(1000, dtype=np.float64))
        self.assertLessEqual(len(thresholds), 103)
        self.assertTrue(np.isneginf(thresholds[0]))
        self.assertTrue(np.isposinf(thresholds[-1]))

    def test_route_mask_directions_never_route_invalid(self):
        scores = np.array([.1, .5, .9])
        valid = np.array([True, False, True])
        np.testing.assert_array_equal(
            route_mask(scores, valid, 'ge', .5), [False, False, True])
        np.testing.assert_array_equal(
            route_mask(scores, valid, 'le', .5), [True, False, False])

    def test_routed_boxes_change_only_xy_for_selected_valid_proposals(self):
        boxes_f = np.array([[[1, 2, 3, 4, 5, 6, .7],
                             [8, 9, 10, 11, 12, 13, 1.4]]], dtype=np.float64)
        boxes_pxy = boxes_f.copy()
        boxes_pxy[0, 0, :2] = [101, 102]
        boxes_pxy[0, 1, :2] = [108, 109]
        export = {
            'boxes_f': boxes_f,
            'boxes_pxy': boxes_pxy,
            'valid': np.array([[True, False]]),
        }
        routed = routed_boxes(export, np.array([[True, False]]))
        np.testing.assert_array_equal(routed[0, 0, :2], [101, 102])
        np.testing.assert_array_equal(routed[0, 1], boxes_f[0, 1])
        np.testing.assert_array_equal(routed[..., 2:], boxes_f[..., 2:])
        with self.assertRaises(ValueError):
            routed_boxes(export, np.array([[False, True]]))

    def test_calibration_tie_break_is_direction_specific(self):
        common = {
            'ap_3d_moderate': 88.0,
            'routed_count': 5,
            'bev_delta_abs': .1,
        }
        ge = choose_calibration_candidate([
            {**common, 'direction': 'ge', 'threshold': .2},
            {**common, 'direction': 'ge', 'threshold': .8},
        ])
        le = choose_calibration_candidate([
            {**common, 'direction': 'le', 'threshold': .2},
            {**common, 'direction': 'le', 'threshold': .8},
        ])
        self.assertEqual(ge['threshold'], .8)
        self.assertEqual(le['threshold'], .2)

    def test_go_decision_uses_logistic_only(self):
        strong = decide_v6p1([
            {'seed': 1024, 'logistic': {
                'delta_3d_moderate': .3, 'recovery': .4,
                'delta_3d_hard': -.1, 'delta_bev_moderate': -.1}},
            {'seed': 2048, 'logistic': {
                'delta_3d_moderate': .2, 'recovery': .3,
                'delta_3d_hard': 0, 'delta_bev_moderate': -.2}},
        ])
        self.assertEqual(strong['outcome'], 'strong_go')
        weak = decide_v6p1([
            {'seed': 1024, 'logistic': {
                'delta_3d_moderate': .3, 'recovery': .4,
                'delta_3d_hard': 0, 'delta_bev_moderate': 0}},
            {'seed': 2048, 'logistic': {
                'delta_3d_moderate': .05, 'recovery': .1,
                'delta_3d_hard': 0, 'delta_bev_moderate': 0}},
        ])
        self.assertEqual(weak['outcome'], 'weak_go')


if __name__ == '__main__':
    unittest.main()
