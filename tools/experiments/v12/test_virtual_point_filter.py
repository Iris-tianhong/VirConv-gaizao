import ast
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

from .virtual_point_filter import (original_bin_budget, score_points, select_points,
                                   reference_conflicts, gt_membership, validate_points)
from .run_virtual_point_filter import run


class FilterTests(unittest.TestCase):
    def test_far_cap_preserves_near_and_original_low_quotas(self):
        from .run_far_budget_sweep import capped_quotas
        ids = np.array([7]*10 + [8]*10 + [9]*10)
        original = np.array([0]*7 + [5, 10, 3])
        np.testing.assert_array_equal(capped_quotas(ids, original, 1), original)
        q80 = capped_quotas(ids, original, .8)
        q50 = capped_quotas(ids, original, .5)
        np.testing.assert_array_equal(q80[-3:], [5, 8, 3])
        np.testing.assert_array_equal(q50[-3:], [5, 5, 3])
        for scores in [None, np.arange(30), np.zeros(30)]:
            before = select_points(ids, original, 5, scores)
            after = select_points(ids, q50, 5, scores)
            np.testing.assert_array_equal(before[ids < 8], after[ids < 8])
            self.assertFalse(np.any(after & ~before))
        with self.assertRaises(ValueError):
            capped_quotas(ids, original, 1.1)

    def test_independent_benchmark_matches_original_selection(self):
        from .benchmark_sampling import benchmark
        from unittest.mock import patch
        from .virtual_point_filter import neighbor_counts
        virtual = np.array([[10., i * .02, 0] for i in range(30)] + [[30., 0, 0]])
        real = virtual[:3]
        with patch('tools.experiments.v12.benchmark_sampling.neighbor_counts', wraps=neighbor_counts) as query:
            masks, samples, summary = benchmark(virtual, real, 7, repeats=2, warmups=1)
            self.assertEqual(query.call_count, 9)  # 0/1/2 queries per strategy, no sharing
        ids, quotas = original_bin_budget(virtual[:, 0])
        nv, nl, weighted = score_points(virtual, real)
        for name, score in [('random', None), ('density', nv), ('weighted', weighted)]:
            np.testing.assert_array_equal(masks[name], select_points(ids, quotas, 7, score))
        self.assertEqual(len(samples), 6)
        self.assertEqual(len(summary), 3)
        self.assertTrue(all(row['total_ms'] >= 0 for row in samples))

    def test_budget_matches_actual_dataset_methods(self):
        # Execute only the repository's two NumPy methods, without torch/spconv.
        source = Path(os.path.abspath(__file__)).parents[3] / 'pcdet' / 'datasets' / 'dataset.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        methods = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                   and node.name in ('partition', 'input_point_discard')]
        namespace = {'np': np}
        for method in methods:
            module = ast.parse('')
            module.body = [method]
            exec(compile(module, str(source), 'exec'), namespace)
        dummy = type('Original', (), {name: namespace[name] for name in
                                     ('partition', 'input_point_discard')})()
        dummy.dataset_cfg = {}
        rng = np.random.RandomState(42)
        for count in [1, 9, 100, 1000]:
            for rate in [0.2, 0.8, 0.95]:
                points = np.zeros((count, 3))
                points[:, 0] = rng.exponential(12, count)
                ids, quotas = original_bin_budget(points[:, 0], rate)
                selected = dummy.input_point_discard(points, bin_num=10, rate=rate)
                actual_ids = np.minimum((selected[:, 0] / 6).astype(int), 9)
                np.testing.assert_array_equal(np.bincount(actual_ids, minlength=10), quotas)

    def test_density_prefers_cluster_and_retains_exact_budget(self):
        virtual = np.array([[10, 0, 0], [10, 0.1, 0], [10, 0.2, 0], [10, 3, 0.]])
        real = np.array([[10, 0, 0.]])
        nv, nl, scores = score_points(virtual, real, 0.3, 3)
        np.testing.assert_array_equal(nv, [2, 2, 2, 0])
        np.testing.assert_array_equal(nl, [1, 1, 1, 0])
        keep = select_points(np.zeros(4, dtype=int), [3], 7, scores)
        np.testing.assert_array_equal(keep, [True, True, True, False])
        np.testing.assert_array_equal(keep, select_points(np.zeros(4, dtype=int), [3], 7, scores))

    def test_edge_cases(self):
        nv, nl, score = score_points(np.empty((0, 3)), np.empty((0, 3)))
        self.assertEqual(len(nv), 0)
        nv, nl, score = score_points(np.array([[1., 0, 0]]), np.empty((0, 3)))
        self.assertEqual(nv[0], 0)
        for rate, expected in [(0, 3), (1, 0)]:
            _, quotas = original_bin_budget(np.array([0., 6, 70]), rate)
            self.assertEqual(int(quotas.sum()), expected)
        with self.assertRaises(ValueError):
            validate_points(np.array([[0., 0, 0, 3]]))
        with self.assertRaises(ValueError):
            original_bin_budget(np.array([-1.]))

    def test_reference_alignment_unknown_and_quota_backfill(self):
        points = np.array([[1., 0, 0, 1], [2, 0, 0, 1], [3, 0, 0, 1]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'ref.npz'
            np.savez(str(path), source_points=points, camera_z=[10., 15., np.nan],
                     reference_z=[9.9, 10., np.nan], reliable=np.array([True, True, False]))
            residual, conflicts = reference_conflicts(path, points, np.arange(3), 1.)
            np.testing.assert_array_equal(conflicts, [False, True, False])
            self.assertTrue(np.isnan(residual[2]))
            keep = select_points(np.zeros(3, dtype=int), [2], 1, np.array([1., 100., 0.]), conflicts)
            np.testing.assert_array_equal(keep, [True, False, True])
            self.assertEqual(select_points(np.zeros(3, dtype=int), [3], 1,
                                           np.array([1., 100., 0.]), conflicts).sum(), 3)
            with self.assertRaises(ValueError):
                reference_conflicts(path, points[::-1], np.arange(3), 1.)

    def test_camera_gt_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'calib.txt').write_text('R0_rect: 1 0 0 0 1 0 0 0 1\n'
                                          'Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n')
            (root / 'label.txt').write_text('Car 0 0 0 0 0 10 10 2 2 4 10 2 10 0\n'
                                          'Car 0 0 0 0 0 10 10 2 2 4 10 2 10 1.5707963267948966\n')
            points = np.array([[10, 1, 10], [11.5, 1, 10], [10, -0.1, 10], [10, 1, 11.5]])
            results = gt_membership(points, root / 'label.txt', root / 'calib.txt')
            np.testing.assert_array_equal(results[0][3], [True, True, False, False])
            np.testing.assert_array_equal(results[1][3], [True, False, False, True])

    def test_end_to_end_preserves_source_and_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / 'kitti' / 'training' / 'velodyne_depth'
            data.mkdir(parents=True)
            points = np.array([[10, 0, 0, 1], [10, 0.1, 0, 1], [10, 0.2, 0, 1],
                               [30, 4, 0, 1], [10, 0, 0, 2], [-1, 0, 0, 1]], dtype=np.float32)
            source = data / '000006.npy'
            np.save(str(source), points)
            before = source.read_bytes()
            args = Namespace(kitti_root=root / 'kitti', frames=['000006'], frame_list=None,
                             output_dir=root / 'out', radius=0.6, real_weight=3., discard_rate=0.8,
                             seed=1024, bin_num=10, max_distance=60., batch_size=256,
                             point_range=[0, -40, -3, 70.4, 40, 1], voxel_size=[0.05]*3,
                             with_gt=False, plots=False, reference_dir=None, depth_threshold=1.)
            run(args)
            self.assertEqual(before, source.read_bytes())
            with np.load(str(root / 'out' / '000006.npz')) as saved:
                np.testing.assert_array_equal(saved['source_points'], points)
                for name in ['random', 'density', 'weighted']:
                    self.assertIn(4, saved['selected_ids_' + name])
                    self.assertNotIn(5, saved['selected_ids_' + name])
                    self.assertEqual(saved['keep_' + name].sum(), saved['quotas'].sum())
            self.assertTrue((root / 'out' / 'per_frame.csv').is_file())
            with self.assertRaises(ValueError):
                run(args)  # refuses overwrite


if __name__ == '__main__':
    unittest.main()
