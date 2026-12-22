import unittest
import numpy as np
from paint_virtual_points import paint

class Calibration:
    def lidar_to_img(self, xyz):
        return xyz[:, :2], xyz[:, 2]

class PaintingTest(unittest.TestCase):
    def test_mapping_and_modality(self):
        pts = np.zeros((5, 8), np.float32)
        pts[:, :3] = [[1, 0, 1], [-0.1, 0, 1], [0, 0, -1], [0, 0, 1], [2, 0, 1]]
        pts[:, -1] = [1, 1, 1, 2, 1]
        prob = np.zeros((1, 2, 19), np.float32)
        prob[0, 0, 0] = 1
        prob[0, 1, 13] = 1
        out = paint(pts, prob, Calibration(), 'multi')
        self.assertEqual(out.shape, (5, 15))
        np.testing.assert_array_equal(out[:, :8], pts)
        np.testing.assert_array_equal(out[:, -1], pts[:, -1])
        self.assertEqual(out[0, 9], 1)
        self.assertEqual(out[1:, 8:14].sum(), 0)
        road = paint(pts, prob, Calibration(), 'road')
        self.assertEqual(road.shape, (5, 10))
        self.assertEqual(road[:, 8].sum(), 0)

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            paint(np.zeros((1, 8)), np.zeros((2, 2, 19)), Calibration(), 'road')

if __name__ == '__main__':
    unittest.main()
