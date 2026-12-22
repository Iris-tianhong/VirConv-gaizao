import unittest

import numpy as np

from tools.experiments.v7.screen_road_cues import (
    binary_auc,
    heights_above_road,
    points_in_lidar_box,
    ransac_ground_plane,
    select_one_proposal_per_gt,
    source_masks,
    summarize_feature,
)


class FakeExport(dict):
    pass


class TestRoadCueScreen(unittest.TestCase):
    def test_source_masks_and_box_rotation(self):
        points = np.array([[0, 0, 0, 0, 1], [2, 0, 0, 0, 2]], dtype=float)
        virtual, lidar = source_masks(points)
        self.assertEqual(virtual.tolist(), [True, False])
        self.assertEqual(lidar.tolist(), [False, True])
        box = np.array([0, 0, 0, 2, 1, 1, np.pi / 2])
        mask = points_in_lidar_box(points[:, :3], box, xy_margin=0, z_margin=0)
        self.assertEqual(mask.tolist(), [True, False])

    def test_height_sign_matches_kitti_plane_convention(self):
        plane = np.array([0.0, -1.0, 0.0, 1.5])
        points = np.array([[0, 1.5, 10], [0, 1.0, 10], [0, 1.7, 10]])
        np.testing.assert_allclose(heights_above_road(points, plane), [0, 0.5, -0.2])

    def test_auc_handles_ties(self):
        self.assertAlmostEqual(binary_auc([0, 1, 2, 3], [0, 0, 1, 1]), 1.0)
        self.assertAlmostEqual(binary_auc([1, 1, 1, 1], [0, 0, 1, 1]), 0.5)

    def test_ransac_ground_plane_rejects_outliers(self):
        rng = np.random.RandomState(7)
        x = rng.uniform(-10, 10, 300)
        z = rng.uniform(5, 60, 300)
        y = 1.6 + 0.01 * x + rng.normal(0, 0.01, 300)
        ground = np.column_stack([x, y, z])
        outliers = rng.uniform([-10, -2, 5], [10, 4, 60], size=(80, 3))
        plane = ransac_ground_plane(
            np.vstack([ground, outliers]), np.random.RandomState(11),
            iterations=80, inlier_threshold=0.05)
        residual = np.abs(heights_above_road(ground, plane))
        self.assertLess(float(np.median(residual)), 0.02)
        self.assertLess(plane[1], -0.99)

    def test_unique_gt_selection_uses_fusion_score(self):
        export = FakeExport(
            frame_id=np.array(['000001']),
            valid=np.array([[True, True, True]]),
            matched=np.array([[True, True, True]]),
            gt_index=np.array([[0, 0, 1]]),
            scores_f_inference=np.array([[0.2, 0.9, 0.1]]),
        )
        self.assertEqual(select_one_proposal_per_gt(export),
                         [(0, '000001', 1, 0), (0, '000001', 2, 1)])

    def test_feature_summary_direction(self):
        rows = [
            {'cue': 4.0, 'xy_gain': 0.2},
            {'cue': 3.0, 'xy_gain': 0.1},
            {'cue': 1.0, 'xy_gain': -0.1},
            {'cue': 0.0, 'xy_gain': -0.2},
        ]
        summary = summarize_feature(rows, 'cue', gain_threshold=0.01)
        self.assertEqual(summary['association_direction'], 'higher_is_harmful')
        self.assertAlmostEqual(summary['auc_higher_value_predicts_harm'], 1.0)


if __name__ == '__main__':
    unittest.main()
