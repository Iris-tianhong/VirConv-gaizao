import unittest

import numpy as np

from tools.experiments.v8.diagnose_p3a_bev_3d_gap import (
    annotations_to_lidar, class_mask, greedy_match, normalized_names,
    pair_iou, summarize_rows)


class P3AGapDiagnosisTest(unittest.TestCase):
    def test_bytes_class_names_are_normalized_before_masking(self):
        names = normalized_names(np.asarray([b'Car', b'Van', b'Truck']))
        np.testing.assert_array_equal(names, ['Car', 'Van', 'Truck'])
        np.testing.assert_array_equal(class_mask(names, 'Car'), [True, False, False])

    def test_nested_object_names_are_recursively_flattened(self):
        nested = np.empty(1, dtype=object)
        nested[0] = [np.asarray([b'Car', b'Van']), ('Truck',)]
        names = normalized_names(nested, expected_count=3)
        np.testing.assert_array_equal(names, ['Car', 'Van', 'Truck'])
        np.testing.assert_array_equal(class_mask(names, 'Car'), [True, False, False])

    def test_gt_and_prediction_use_same_camera_to_lidar_convention(self):
        annotation = {
            'location': np.asarray([[1.0, 2.0, 3.0]]),
            'dimensions': np.asarray([[4.0, 1.5, 1.8]]),
            'rotation_y': np.asarray([0.2]),
        }
        seen = []

        def canonical_stub(camera_boxes, _calibration):
            seen.append(camera_boxes.copy())
            output = camera_boxes.copy()
            output[:, 2] += output[:, 4] / 2.0
            return output

        first = annotations_to_lidar(
            annotation, object(), converter=canonical_stub)
        second = annotations_to_lidar(
            annotation, object(), converter=canonical_stub)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_allclose(seen[0], [[1.0, 2.0, 3.0, 4.0, 1.5, 1.8, 0.2]])
        self.assertAlmostEqual(first[0, 2], 3.75)

    def test_identical_box_has_unit_iou(self):
        box = np.asarray([10, 2, 0, 4, 2, 2, 0.3], dtype=np.float64)
        bev, iou3d = pair_iou(box, box)
        self.assertAlmostEqual(bev, 1.0, places=7)
        self.assertAlmostEqual(iou3d, 1.0, places=7)

    def test_vertical_shift_preserves_bev_but_reduces_3d(self):
        first = np.asarray([10, 2, 0, 4, 2, 2, 0], dtype=np.float64)
        second = first.copy()
        second[2] = 1.0
        bev, iou3d = pair_iou(first, second)
        self.assertAlmostEqual(bev, 1.0, places=7)
        self.assertAlmostEqual(iou3d, 1.0 / 3.0, places=7)

    def test_greedy_matching_is_one_to_one(self):
        matrix = np.asarray([[0.9, 0.8], [0.85, 0.1]])
        self.assertEqual(greedy_match(matrix, 0.1), [(0, 0), (1, 1)])

    def test_gap_rate_uses_all_gt_denominator(self):
        rows = [{
            'distance_m': 20.0, 'bev_iou': 0.8, 'iou3d': 0.6,
            'abs_x': 0.0, 'abs_y': 0.0, 'abs_z': 0.5,
            'abs_l': 0.0, 'abs_w': 0.0, 'abs_h': 0.2, 'abs_yaw': 0.0,
        }]
        result = summarize_rows(rows, np.asarray([20.0, 21.0]), 0, 30, 0.7)
        self.assertEqual(result['bev_good_3d_bad_count'], 1)
        self.assertEqual(result['bev_good_3d_bad_rate_all_gt'], 0.5)
        self.assertEqual(result['bev_good_3d_bad_rate_given_bev_good'], 1.0)


if __name__ == '__main__':
    unittest.main()
