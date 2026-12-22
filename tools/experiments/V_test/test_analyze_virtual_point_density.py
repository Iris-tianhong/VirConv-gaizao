import unittest

import numpy as np

from tools.experiments.analyze_virtual_point_density import (
    distance_bin,
    points_in_lidar_box,
    source_masks,
)


class TestVirtualPointDensity(unittest.TestCase):
    def test_distance_bins(self):
        self.assertEqual(distance_bin(0.0), '0-20m')
        self.assertEqual(distance_bin(20.0), '20-30m')
        self.assertEqual(distance_bin(50.0), '50m+')

    def test_source_masks_reject_unknown_tag(self):
        points = np.array([[0, 0, 0, 0, 3]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, 'unknown'):
            source_masks(points)

    def test_oriented_box_membership(self):
        box = np.array([0, 0, 0, 4, 2, 2, np.pi / 2])
        points = np.array([[0, 1.9, 0], [1.1, 0, 0], [0, 2.1, 0]], dtype=np.float64)
        np.testing.assert_array_equal(points_in_lidar_box(points, box), [True, False, False])


if __name__ == '__main__':
    unittest.main()
