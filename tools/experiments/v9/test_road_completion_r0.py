import unittest
import tempfile
from pathlib import Path

import numpy as np

from .road_completion_r0 import (
    angle_error_degrees, evaluate_frame, fit_height_plane, patch_metrics,
    load_road_points, similarity_guided_fit, summarize, write_outputs)


class RoadCompletionGeometryTest(unittest.TestCase):

    def test_plane_fit_and_metrics(self):
        xs, ys = np.meshgrid(np.linspace(25, 30, 6), np.linspace(-2, 0, 5))
        points = np.column_stack((xs.ravel(), ys.ravel(),
                                  0.01 * xs.ravel() - 0.02 * ys.ravel() - 1.7))
        model = fit_height_plane(points)
        self.assertTrue(np.allclose(model['coefficients'], [0.01, -0.02, -1.7]))
        self.assertAlmostEqual(angle_error_degrees(
            model['coefficients'], model['coefficients']), 0.0)
        metrics = patch_metrics(model['coefficients'], model['coefficients'],
                                (25, 30, -2, 0))
        self.assertAlmostEqual(metrics['height_mae_m'], 0.0)
        self.assertFalse(metrics['failed'])

    def test_guided_fit_pulls_noisy_sparse_plane_toward_neighbor(self):
        neighbor_points = np.asarray([
            [20., -2., -1.50], [20., 0., -1.50], [25., -2., -1.45],
            [25., 0., -1.45], [22.5, -1., -1.475],
        ])
        sparse_points = np.asarray([
            [25.2, -1.9, -1.39], [29.7, -1.8, -1.34], [29.5, -0.1, -1.30],
        ])
        neighbor = fit_height_plane(neighbor_points)
        sparse = fit_height_plane(sparse_points)
        guided, diagnostics = similarity_guided_fit(
            sparse_points, sparse, neighbor, (25., 30., -2., 0.),
            regularization=4.0, max_boundary_gap_m=1.0)
        truth = np.asarray([0.01, 0.0, -1.7])
        sparse_error = patch_metrics(
            sparse['coefficients'], truth, (25., 30., -2., 0.))['height_mae_m']
        guided_error = patch_metrics(
            guided['coefficients'], truth, (25., 30., -2., 0.))['height_mae_m']
        self.assertGreater(diagnostics['similarity_weight'], 0.0)
        self.assertLess(guided_error, sparse_error)

    def test_end_to_end_outputs_all_methods_and_decision(self):
        rng = np.random.RandomState(7)
        patches = []
        for x0 in (20., 25., 30., 35.):
            xs = rng.uniform(x0, x0 + 5., 60)
            ys = rng.uniform(-2., 0., 60)
            zs = 0.01 * xs - 1.7 + rng.normal(0., 0.015, 60)
            patches.append(np.column_stack((xs, ys, zs)))
        rows = evaluate_frame(
            'synthetic', np.vstack(patches), (0.1, 0.2, 0.3), 3, rng,
            min_full_points=20, regularization=3.0)
        self.assertGreater(len(rows), 0)
        self.assertEqual(set(row['method'] for row in rows), {
            'sparse_fit', 'neighbor', 'similarity_guided'})
        summary = summarize(rows)
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(len(summary['aggregate']), 9)

    def test_kitti_input_and_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            velodyne = root / 'velodyne'
            ground = root / 'ground'
            output = root / 'output'
            velodyne.mkdir()
            ground.mkdir()
            points = np.asarray([
                [25., -1., -1.5, .2], [26., -1., -1.5, .2],
                [27., -1., -1.5, .2], [26., 4., 0.5, .2],
            ], dtype=np.float32)
            points.tofile(str(velodyne / '000001.bin'))
            np.savez_compressed(str(ground / '000001.npz'),
                                ground_mask=np.asarray([1, 1, 1, 0], dtype=bool))
            road, source = load_road_points(
                velodyne / '000001.bin', ground, (5., 70., -8., 8.), (5., 2.))
            self.assertEqual(source, 'ground_mask')
            self.assertEqual(len(road), 3)
            summary = summarize([])
            write_outputs(output, [], summary)
            self.assertTrue((output / 'summary.json').is_file())
            self.assertTrue((output / 'report.md').is_file())


if __name__ == '__main__':
    unittest.main()
