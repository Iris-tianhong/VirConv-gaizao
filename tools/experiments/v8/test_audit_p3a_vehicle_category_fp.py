import unittest

import numpy as np

from tools.experiments.v8.audit_p3a_vehicle_category_fp import (
    box_iou_2d, prediction_category)


class P3AVehicleCategoryAuditTest(unittest.TestCase):
    def test_object_category_uses_bev_overlap(self):
        prediction = np.asarray([10, 0, 0, 4, 2, 2, 0], dtype=np.float64)
        names = np.asarray(['Truck'])
        category, overlap, overlap_type = prediction_category(
            prediction, np.asarray([0, 0, 10, 10]), names,
            prediction.reshape(1, 7), np.empty((0, 4)), 0.3, 0.5)
        self.assertEqual(category, 'Truck')
        self.assertAlmostEqual(overlap, 1.0)
        self.assertEqual(overlap_type, 'bev')

    def test_dontcare_is_fallback_after_no_3d_object(self):
        prediction = np.asarray([10, 0, 0, 4, 2, 2, 0], dtype=np.float64)
        category, overlap, overlap_type = prediction_category(
            prediction, np.asarray([0, 0, 10, 10]), np.empty(0),
            np.empty((0, 7)), np.asarray([[0, 0, 10, 10]]), 0.3, 0.5)
        self.assertEqual(category, 'DontCare')
        self.assertAlmostEqual(overlap, 1.0)
        self.assertEqual(overlap_type, '2d')

    def test_unmatched_prediction_is_background(self):
        prediction = np.asarray([10, 0, 0, 4, 2, 2, 0], dtype=np.float64)
        category, _, _ = prediction_category(
            prediction, np.asarray([0, 0, 10, 10]), np.empty(0),
            np.empty((0, 7)), np.asarray([[20, 20, 30, 30]]), 0.3, 0.5)
        self.assertEqual(category, 'Background')

    def test_two_dimensional_iou(self):
        values = box_iou_2d(
            np.asarray([0, 0, 10, 10]),
            np.asarray([[0, 0, 10, 10], [10, 10, 20, 20]]))
        np.testing.assert_allclose(values, [1.0, 0.0])


if __name__ == '__main__':
    unittest.main()
