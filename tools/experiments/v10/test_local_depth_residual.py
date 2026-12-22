import unittest

import numpy as np

from .analyze_local_depth_residual import SCORES, evaluate_group
from .analyze_lidar_depth_residual import lidar_reference
from .analyze_two_views import look_rotation, render_view, score_queries
from .analyze_vpa_v2 import available_mean
from .analyze_vpa_v3 import budget_curve
from .run_local_depth_residual import coverage_rows, fit_reference_depth


class TestLocalDepthResidual(unittest.TestCase):
    def test_recovers_sloped_plane_without_using_query_depth(self):
        x, y = np.meshgrid(np.arange(17), np.arange(17))
        depth = 1 / (0.04 + 0.0005 * x + 0.0003 * y)
        expected = depth[8, 8]
        depth[8, 8], depth[9, 8] = 60, 50
        reference, support, _ = fit_reference_depth(depth, np.array([8]), np.array([8]), 3, 12)
        self.assertAlmostEqual(reference[0], expected, places=3)
        self.assertEqual(support[0], 48)
        self.assertGreater(60 - reference[0], 2)

    def test_mask_boundary_uses_only_the_query_instance(self):
        instances = np.zeros((11, 11), dtype=np.int32)
        instances[:, :5] = 1
        depth = np.where(instances > 0, 20.0, 40.0)
        reference, support, edge = fit_reference_depth(
            depth, np.array([4, 5]), np.array([5, 5]), 3, 12, instances)
        np.testing.assert_allclose(reference, [20, 40])
        np.testing.assert_array_equal(support, [27, 27])
        np.testing.assert_array_equal(edge, [True, False])

    def test_collinear_or_missing_support_is_unscored(self):
        depth = np.zeros((9, 13), dtype=np.float32)
        depth[4, :7] = 20
        reference, support, _ = fit_reference_depth(depth, np.array([3, 10]), np.array([4, 4]), 3, 3)
        self.assertTrue(np.isnan(reference).all())
        np.testing.assert_array_equal(support, [6, 0])

    def test_roi_and_mask_coverage_keep_distinct_denominators(self):
        rows = {"u": np.arange(4), "object_class": np.array(["Car", "Car", "Car", "Background"]),
                "distance": np.array([20, 40, 59, 60]), "valid_gt": np.array([True, False, True, True]),
                "valid_fit": np.array([True, True, False, True]), "car_instance_id": np.array([1, 0, 2, 0]),
                "car_mask_edge": np.array([False, False, True, False])}
        coverage = dict(coverage_rows(rows))
        self.assertEqual(coverage["detector", "all"], [4, 3, 3, 2])
        self.assertEqual(coverage["car_2d_roi", "all"], [3, 2, 2, 1])
        self.assertEqual(coverage["car_mask_projection", "all"], [2, 2, 1, 1])
        self.assertEqual(coverage["car_mask_edge", "40_60"], [1, 1, 0, 0])

    def test_ranking_uses_shared_support_and_signed_rear_tail(self):
        rows = {"signed_error": np.array([4., -8., 2., 3.]), "valid_fit": np.array([True, True, True, False])}
        rows.update({name: np.array([1., 1., 1., 2.]) for name in SCORES})
        metrics, common = evaluate_group(rows, "all")
        np.testing.assert_array_equal(common, [True, True, True, False])
        for result in metrics:
            self.assertEqual(result["labelled_positive"], 2)
            self.assertEqual(result["common_positive"], 1)
            self.assertAlmostEqual(result["auprc"], 1 / 3)
            self.assertAlmostEqual(result["top10_recall"], 0.1)

    def test_lidar_requires_one_layer_surrounding_the_query(self):
        depth = np.zeros((21, 21))
        depth[np.ix_([5, 9, 15], [6, 14])] = 20
        depth[10, 10] = 50  # The center is never used as an anchor.
        query = np.array([10])
        reference, status, anchors = lidar_reference(depth, query, query)
        np.testing.assert_allclose(reference, [20])
        self.assertEqual((status[0], anchors[0]), (0, 6))

        depth[np.ix_([6, 8, 14], [7, 13])] = 35
        reference, status, _ = lidar_reference(depth, query, query)
        self.assertTrue(np.isnan(reference[0]))
        self.assertEqual(status[0], 2)

        depth[:11, :] = 0
        depth[np.ix_([12, 13, 15], [6, 14])] = 20
        depth[14, :] = 0
        reference, status, _ = lidar_reference(depth, query, query)
        self.assertTrue(np.isnan(reference[0]))
        self.assertEqual(status[0], 3)

    def test_second_view_can_expose_same_point_hidden_in_original(self):
        cloud = np.array([[0., 0., 2.], [0., 0., 4.], [0., 0., -1.]])
        intrinsics = np.array([[12., 0., 6.], [0., 12., 6.], [0., 0., 1.]])
        center = np.array([0.5, -0.1, 0.])
        original = render_view(cloud, intrinsics, np.zeros(3), np.eye(3), (13, 13))
        oblique = render_view(cloud, intrinsics, center, look_rotation(center), (13, 13))
        query = np.arange(len(cloud))
        np.testing.assert_array_equal(score_queries(original, query)[1], [True, False, False])
        np.testing.assert_array_equal(score_queries(oblique, query)[1], [True, True, False])

    def test_same_car_neighbors_use_the_query_roi_even_if_query_is_outside_box(self):
        pixel = np.array([[6, 6], [3, 3], [4, 3], [5, 3], [6, 3], [7, 3], [8, 3], [9, 3]])
        z = np.array([20., 20., 20., 20., 20., 20., 20., 15.])
        point_map = np.full((13, 13), -1, dtype=np.int32)
        depth = np.zeros((13, 13), dtype=np.float32)
        point_map[pixel[:, 1], pixel[:, 0]] = np.arange(len(pixel))
        depth[pixel[:, 1], pixel[:, 0]] = z
        render = pixel, z, point_map, depth
        query = np.array([0])
        _, _, raw, count = score_queries(render, query, return_counts=True)
        _, _, local, local_count = score_queries(render, query, np.array([0, 1, 1, 1, 1, 1, 1, 2]),
                                                  np.array([1]), return_counts=True)
        self.assertEqual((count[0], local_count[0]), (7, 6))
        self.assertAlmostEqual(raw[0], 1 / 7)
        self.assertEqual(local[0], 0)

    def test_available_view_uses_only_observed_scores(self):
        result = available_mean(np.array([0.2, np.nan, 0.1, np.nan]), np.array([0.4, 0.8, np.nan, np.nan]))
        np.testing.assert_allclose(result, [0.3, 0.8, 0.1, np.nan])

    def test_trimmed_surface_rejects_outliers_and_does_not_use_center(self):
        x, y = np.meshgrid(np.arange(11), np.arange(11))
        depth = 1 / (0.04 + 0.0005 * x + 0.0003 * y)
        reference = depth[5, 5]
        depth[5, 5], depth[6, 5] = 45, 39
        uv = np.array([5])
        fitted, _, _ = fit_reference_depth(depth, uv, uv, 3, 6, trim_m=0.30)
        np.testing.assert_allclose(fitted, [reference], atol=1e-5)

        two_layers = np.where((x + y) % 2 == 0, 20.0, 24.0)
        fitted, _, _ = fit_reference_depth(two_layers, uv, uv, 3, 6, trim_m=0.30)
        self.assertTrue(np.isnan(fitted[0]))

    def test_budget_uses_all_points_and_never_picks_unscored_tails(self):
        inspected, found = budget_curve(np.array([3., 4., 0., 0.]), np.array([np.nan, 0.9, 0.1, np.nan]),
                                        [0.0, 0.25, 0.5, 1.0])
        np.testing.assert_allclose(inspected, [0, 1, 2, 2])
        np.testing.assert_allclose(found, [0, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
