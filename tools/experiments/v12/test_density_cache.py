import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .density_cache import density_scores, cache_stats
from .detector_sampling import sample_for_detector
from .virtual_point_filter import neighbor_counts, original_bin_budget, capped_quotas, select_points


class DensityCacheTests(unittest.TestCase):
    def test_selective_queries_include_untouched_neighbors(self):
        xyz = np.array([[47.9, 0., 0.], [48.1, 0, 0], [60, 0, 0]])
        scores = density_scores(xyz, np.array([False, True, True]), .6)
        np.testing.assert_array_equal(scores, [0, 1, 0])

    def test_hits_invalidation_and_rng(self):
        rng = np.random.RandomState(4)
        xyz = rng.uniform(0, 1, (50, 3))
        mask = np.ones(50, dtype=np.bool_)
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).absolute().parent)) as folder:
            cache_stats(reset=True)
            expected = density_scores(xyz, mask, .6, folder)
            with patch('tools.experiments.v12.density_cache.neighbor_counts', side_effect=AssertionError('cache miss')):
                np.testing.assert_array_equal(expected, density_scores(xyz, mask, .6, folder))
            self.assertEqual(cache_stats()['hits'], 1)
            density_scores(xyz[::-1], mask, .6, folder)
            density_scores(xyz, mask, .7, folder)
            mask[0] = False
            density_scores(xyz, mask, .6, folder)
            self.assertEqual(cache_stats()['misses'], 4)
            self.assertEqual(len(list(Path(folder).rglob('*.npz'))), 4)

    def test_full_selection_matches_prior_algorithm_and_rng(self):
        rng = np.random.RandomState(12)
        xyz = np.column_stack((rng.uniform(0, 70, 300), rng.uniform(-2, 2, 300), rng.uniform(-1, .5, 300)))
        points = np.column_stack((xyz, np.arange(300)))
        bins, budgets = original_bin_budget(xyz[:, 0])
        budgets = capped_quotas(bins, budgets, .5)
        scores = neighbor_counts(xyz, xyz, .6)-1
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).absolute().parent)) as folder:
            np.random.seed(666)
            seed = int(np.random.randint(0, 2147483647))
            expected = points[select_points(bins, budgets, seed, scores)]
            next_rng = np.random.rand(5)
            for cache in [None, folder, folder]:
                np.random.seed(666)
                actual = sample_for_detector(points, [0,-40,-3,70.4,40,1], .8, 'density_far50', cache_dir=cache)
                np.testing.assert_array_equal(expected, actual)
                np.testing.assert_array_equal(next_rng, np.random.rand(5))

    def test_corrupt_cache_rejected(self):
        xyz = np.array([[1., 0, 0], [1.1, 0, 0]])
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).absolute().parent)) as folder:
            density_scores(xyz, np.ones(2, dtype=bool), .6, folder)
            path = next(Path(folder).rglob('*.npz'))
            np.savez(str(path), scores=np.zeros(2, dtype=np.int64), sha256=np.array('wrong'))
            with self.assertRaises(ValueError):
                density_scores(xyz, np.ones(2, dtype=bool), .6, folder)


if __name__ == '__main__':
    unittest.main()

