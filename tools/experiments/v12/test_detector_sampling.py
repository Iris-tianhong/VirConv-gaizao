"""CPU checks for the actual dataset dispatch and train/eval sampling policy."""
import ast
import os
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from .detector_sampling import sample_for_detector
from .virtual_point_filter import original_bin_budget, capped_quotas, select_points, neighbor_counts


class DetectorSamplingTests(unittest.TestCase):
    def setUp(self):
        self.bounds = [0, -40, -3, 70.4, 40, 1]
        rng = np.random.RandomState(4)
        self.points = rng.uniform(0, 1, (120, 8)).astype(np.float32)
        self.points[:, 0] = np.repeat([10, 32, 49, 60], 30)
        self.points[:, 1:3] *= .3
        self.points[:, -1] = 1
        self.points[:, 3] = np.arange(120)  # original row identity through features

    def test_matches_offline_selection_preserves_features_and_input(self):
        p = self.points.copy()
        for strategy in ['random_far50', 'density_far50']:
            out = sample_for_detector(p, self.bounds, .8, strategy, seed=7)
            bins, quotas = original_bin_budget(p[:, 0])
            quotas = capped_quotas(bins, quotas, .5)
            score = neighbor_counts(p[:, :3], p[:, :3], .6)-1 if strategy == 'density_far50' else None
            expected = p[select_points(bins, quotas, 7, score)]
            np.testing.assert_array_equal(out, expected)
            np.testing.assert_array_equal(p, self.points)
            np.testing.assert_array_equal(out, p[out[:, 3].astype(int)])
            self.assertEqual(np.count_nonzero(out[:, 0] == 60), 15)

    def test_range_empty_and_parent_rng(self):
        outliers = self.points[:3].copy()
        outliers[:, 0] = [-1, 70.4, 100]
        self.assertEqual(sample_for_detector(outliers, self.bounds, .8, 'density_far50').shape, (0, 8))
        states = []
        for strategy in ['random_far50', 'density_far50']:
            np.random.seed(666)
            sample_for_detector(self.points, self.bounds, .8, strategy)
            states.append(np.random.rand(10))
        np.testing.assert_array_equal(*states)
        with self.assertRaises(ValueError):
            sample_for_detector(self.points, self.bounds, .8, 'unknown')

    def test_actual_dataset_method_routes_train_and_eval(self):
        path = Path(os.path.abspath(__file__)).parents[3]/'pcdet/datasets/dataset.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name=='input_point_discard')
        module = ast.parse(''); module.body = [node]
        ns = {'np': np}
        exec(compile(module, str(path), 'exec'), ns)
        dummy = type('Dataset', (), {'input_point_discard': ns['input_point_discard']})()
        dummy.dataset_cfg = {'V12_VIRTUAL_SAMPLING': 'density_far50', 'V12_DENSITY_RADIUS': .6}
        dummy.point_cloud_range = self.bounds
        outputs = []
        for training in [True, False]:
            dummy.training = training
            np.random.seed(666)
            with patch('tools.experiments.v12.detector_sampling.sample_for_detector', wraps=sample_for_detector) as call:
                outputs.append(dummy.input_point_discard(self.points, bin_num=2 if training else 10, rate=.8))
                self.assertEqual(call.call_count, 1)
        np.testing.assert_array_equal(*outputs)
        dummy.dataset_cfg['V12_DENSITY_CACHE_DIR'] = 'validation-cache'
        for training in [True, False]:
            dummy.training = training
            with patch('tools.experiments.v12.detector_sampling.sample_for_detector', return_value=self.points) as call:
                dummy.input_point_discard(self.points)
                self.assertEqual(call.call_args[1]['cache_dir'], None if training else 'validation-cache')


if __name__ == '__main__':
    unittest.main()
