import unittest

import numpy as np

from tools.experiments.v7.cross_seed_geometry_logistic import (
    bootstrap_auc_interval,
    fit_preprocessor,
    split_for_frame,
    transform,
)


class TestCrossSeedGeometryLogistic(unittest.TestCase):
    def test_frame_split_is_stable(self):
        first = split_for_frame('000123', 0.3, 7)
        self.assertEqual(first, split_for_frame('000123', 0.3, 7))
        self.assertIn(first, ('train', 'heldout'))

    def test_preprocessor_imputes_and_scales(self):
        matrix = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 8.0]])
        median, mean, scale = fit_preprocessor(matrix)
        result = transform(matrix, median, mean, scale)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result.mean(axis=0), 0.0, atol=1e-12)

    def test_bootstrap_auc_interval_contains_perfect_auc(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertEqual(bootstrap_auc_interval(
            labels, scores, seed=3, iterations=20), [1.0, 1.0])


if __name__ == '__main__':
    unittest.main()
