import unittest
import tempfile
from pathlib import Path

import numpy as np
import yaml

from tools.experiments.v8.road_relative_features_p3a import (
    append_road_features, fit_ground_inliers, road_features)
from tools.experiments.v8.summarize_road_relative_feature_p3a import (
    subset_annotations)
from tools.experiments.v8.run_road_relative_feature_p3a import (
    _resolve_config_tree)


def synthetic_points():
    rng = np.random.RandomState(17)
    x = rng.uniform(0.0, 60.0, 700)
    y = rng.uniform(-20.0, 20.0, 700)
    z = 0.01 * x - 0.02 * y - 1.7 + rng.normal(0.0, 0.015, 700)
    lidar = np.column_stack((x, y, z, np.ones((700, 4)), np.full(700, 2.0))).astype(np.float32)
    vx = rng.uniform(5.0, 55.0, 80)
    vy = rng.uniform(-15.0, 15.0, 80)
    vz = 0.01 * vx - 0.02 * vy - 0.2
    virtual = np.column_stack((vx, vy, vz, np.ones((80, 4)), np.ones(80))).astype(np.float32)
    return lidar, virtual


class RoadRelativeFeatureTest(unittest.TestCase):
    def test_nested_base_config_is_resolved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / 'dataset.yaml'
            model = root / 'model.yaml'
            dataset.write_text(
                'POINT_CLOUD_RANGE: [0, -40, -3, 70.4, 40, 1]\n'
                'DATASET: BaseDataset\n', encoding='utf-8')
            model.write_text(
                'DATA_CONFIG:\n'
                '  _BASE_CONFIG_: "%s"\n'
                '  DATASET: ModelDataset\n'
                'MODEL:\n'
                '  NAME: VoxelRCNN\n' % dataset.as_posix(), encoding='utf-8')
            top = {
                '_BASE_CONFIG_': model.as_posix(),
                'DATA_CONFIG': {'DATASET': 'P3ADataset'},
            }
            resolved = _resolve_config_tree(top, root / 'top.yaml', yaml)
            self.assertEqual(resolved['DATA_CONFIG']['DATASET'], 'P3ADataset')
            self.assertEqual(
                resolved['DATA_CONFIG']['POINT_CLOUD_RANGE'],
                [0, -40, -3, 70.4, 40, 1])
            self.assertEqual(resolved['MODEL']['NAME'], 'VoxelRCNN')

    def test_plane_and_height(self):
        lidar, virtual = synthetic_points()
        model, ground = fit_ground_inliers(lidar, iterations=48)
        self.assertIsNotNone(model)
        self.assertGreater(len(ground), 600)
        features = road_features(virtual[:, :3], model, ground)
        self.assertAlmostEqual(float(np.median(features[:, 0])), 1.5, places=1)
        self.assertAlmostEqual(float(np.median(features[:, 1])), 0.01, places=2)
        self.assertAlmostEqual(float(np.median(features[:, 2])), -0.02, places=2)
        self.assertTrue(np.all((features[:, 3] >= 0) & (features[:, 3] <= 1)))

    def test_vp_only_preserves_original_and_zeros_lidar(self):
        lidar, virtual = synthetic_points()
        lidar_out, virtual_out, diagnostics = append_road_features(
            lidar, virtual, mode='VP_ONLY', iterations=48)
        np.testing.assert_array_equal(lidar_out[:, :8], lidar)
        np.testing.assert_array_equal(virtual_out[:, :8], virtual)
        np.testing.assert_array_equal(lidar_out[:, 8:], 0.0)
        self.assertGreater(float(np.abs(virtual_out[:, 8:]).sum()), 0.0)
        self.assertTrue(diagnostics['road_model_valid'])

    def test_all_encodes_both_streams(self):
        lidar, virtual = synthetic_points()
        lidar_out, virtual_out, _ = append_road_features(
            lidar, virtual, mode='ALL', iterations=48)
        self.assertEqual(lidar_out.shape[1], 13)
        self.assertEqual(virtual_out.shape[1], 13)
        self.assertGreater(float(np.abs(lidar_out[:, 8:]).sum()), 0.0)

    def test_missing_ground_is_safe(self):
        lidar = np.zeros((2, 8), dtype=np.float32)
        virtual = np.ones((3, 8), dtype=np.float32)
        lidar_out, virtual_out, diagnostics = append_road_features(
            lidar, virtual, mode='ALL')
        self.assertFalse(diagnostics['road_model_valid'])
        np.testing.assert_array_equal(lidar_out[:, 8:12], 0.0)
        np.testing.assert_array_equal(virtual_out[:, 8:12], 0.0)
        self.assertTrue(np.isfinite(lidar_out).all())
        self.assertTrue(np.isfinite(virtual_out).all())

    def test_distance_subset_keeps_dontcare_only_for_ground_truth(self):
        annotations = {
            'name': np.asarray(['Car', 'Car', 'DontCare']),
            'location': np.asarray([[1, 0, 10], [1, 0, 50], [1, 0, 50]], dtype=np.float32),
            'score': np.asarray([0.9, 0.8, 0.0], dtype=np.float32),
        }
        gt = subset_annotations(annotations, 0.0, 30.0, keep_dontcare=True)
        det = subset_annotations(annotations, 0.0, 30.0, keep_dontcare=False)
        self.assertEqual(gt['name'].tolist(), ['Car', 'DontCare'])
        self.assertEqual(det['name'].tolist(), ['Car'])


if __name__ == '__main__':
    unittest.main()
