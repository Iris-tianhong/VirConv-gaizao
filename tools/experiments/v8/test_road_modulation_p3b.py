import tempfile
import unittest
from pathlib import Path

import numpy as np
from tools.experiments.v8.road_modulation_features_p3b import (
    DEFAULT_GROUND_MARKER, append_ground_markers,
    load_patchwork_ground, patchwork_road_features, split_ground_markers)

try:
    import torch
    from tools.experiments.v8.road_modulation_p3b import ZeroInitRoadModulation
except ImportError:
    torch = None
    ZeroInitRoadModulation = None


class RoadModulationP3BTest(unittest.TestCase):
    def test_binary_ground_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '000001.bin'
            expected = np.asarray([
                [1.0, 2.0, -1.7, 0.4],
                [3.0, 4.0, -1.6, 0.5]], dtype=np.float32)
            expected.tofile(str(path))
            np.testing.assert_array_equal(
                load_patchwork_ground(path, num_features=4), expected[:, :3])

    def test_npz_ground_indices_select_raw_velodyne(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '000001.npz'
            source = np.asarray([
                [1.0, 2.0, -1.7, 0.1],
                [3.0, 4.0, -1.6, 0.2],
                [5.0, 6.0, -1.5, 0.3]], dtype=np.float32)
            np.savez_compressed(
                str(path),
                ground_mask=np.asarray([True, False, True]),
                ground_idx=np.asarray([2, 0], dtype=np.int64),
                centers=np.zeros((1, 3), dtype=np.float32),
                normals=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32))
            actual = load_patchwork_ground(path, source_points=source)
            np.testing.assert_array_equal(actual, source[[2, 0], :3])

    def test_npz_indices_require_matching_source_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '000001.npz'
            np.savez_compressed(
                str(path), ground_idx=np.asarray([3], dtype=np.int64))
            with self.assertRaisesRegex(ValueError, 'raw Velodyne count'):
                load_patchwork_ground(
                    path, source_points=np.zeros((3, 4), dtype=np.float32))

    def test_marker_round_trip_does_not_change_lidar(self):
        lidar = np.zeros((5, 8), dtype=np.float32)
        lidar[:, -1] = 2.0
        ground = np.asarray([[1.0, 2.0, -1.7], [3.0, 4.0, -1.6]],
                            dtype=np.float32)
        combined = append_ground_markers(lidar, ground)
        restored, restored_ground = split_ground_markers(combined)
        np.testing.assert_array_equal(restored, lidar)
        np.testing.assert_array_equal(restored_ground, ground)
        self.assertTrue(np.all(combined[-2:, 3] == DEFAULT_GROUND_MARKER))

    def test_patchwork_features_follow_plane(self):
        xs, ys = np.meshgrid(np.linspace(0, 20, 12), np.linspace(-5, 5, 8))
        zs = 0.01 * xs - 0.02 * ys - 1.7
        ground = np.column_stack((xs.ravel(), ys.ravel(), zs.ravel()))
        query = np.asarray([[10.0, 0.0, -0.1]], dtype=np.float32)
        features, valid = patchwork_road_features(query, ground)
        self.assertTrue(valid)
        self.assertAlmostEqual(float(features[0, 0]), 1.5, places=2)
        self.assertAlmostEqual(float(features[0, 1]), 0.01, places=2)
        self.assertAlmostEqual(float(features[0, 2]), -0.02, places=2)

    def test_zero_init_is_exact_identity_and_has_gradients(self):
        if torch is None:
            self.skipTest('PyTorch is not installed in this local test environment')
        adapter = ZeroInitRoadModulation(feature_dim=8, hidden_dim=16)
        features = torch.randn(9, 8, requires_grad=True)
        road = torch.randn(9, 4)
        output = adapter(features, road)
        self.assertTrue(torch.equal(output, features))
        output.square().mean().backward()
        self.assertGreater(float(adapter.mlp[-1].weight.grad.abs().sum()), 0.0)


if __name__ == '__main__':
    unittest.main()
