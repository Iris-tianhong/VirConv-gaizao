import unittest

import numpy as np

from tools.experiments.v7.run_frozen_geometry_policy import (
    route_from_threshold,
    threshold_for_rate,
    unique_gt_training_mask,
)


class TestFrozenGeometryPolicy(unittest.TestCase):
    def test_threshold_routes_top_fraction(self):
        scores = np.arange(100, dtype=float).reshape(10, 10)
        valid = np.ones_like(scores, dtype=bool)
        threshold = threshold_for_rate(scores, valid, 0.1)
        route = route_from_threshold(scores, valid, threshold)
        self.assertEqual(int(route.sum()), 10)

    def test_unique_gt_training_mask_uses_one_proposal(self):
        export = {
            'frame_id': np.array(['000001']),
            'valid': np.array([[True, True, True]]),
            'matched': np.array([[True, True, True]]),
            'gt_index': np.array([[0, 0, 1]]),
            'scores_f_inference': np.array([[0.2, 0.9, 0.5]]),
            'gain': np.array([[0.2, 0.1, -0.2]]),
        }
        mask = unique_gt_training_mask(export, ['000001'], 0.01)
        self.assertEqual(mask.tolist(), [[False, True, True]])


if __name__ == '__main__':
    unittest.main()
