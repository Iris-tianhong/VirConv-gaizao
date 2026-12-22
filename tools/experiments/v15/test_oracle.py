import unittest
import numpy as np
from tools.experiments.v15.oracle import areas, corners, intersection, iou3d, intervene, match


class OracleTest(unittest.TestCase):
    def setUp(self):
        self.gt = np.array([[60., 0, 0, 4, 2, 2, .3]])

    def test_z_rescues_bev_matched_3d_miss(self):
        p = self.gt.copy()
        p[:, 2] = 2
        overlap = areas(p, self.gt)
        self.assertAlmostEqual(overlap[0, 0], 8)
        self.assertEqual(match(iou3d(p, self.gt, overlap), np.ones(1), .7)[0], -1)
        changed = intervene(p, self.gt, np.array([0]), 'z')
        self.assertAlmostEqual(iou3d(changed, self.gt, overlap)[0, 0], 1)
        np.testing.assert_array_equal(changed[:, [0, 1, 3, 4, 5, 6]], p[:, [0, 1, 3, 4, 5, 6]])
        self.assertEqual(p[0, 2], 2)

    def test_height_coupling(self):
        p = self.gt.copy()
        p[:, 5] = 4
        overlap = areas(p, self.gt)
        self.assertAlmostEqual(iou3d(p, self.gt, overlap)[0, 0], .5)
        changed = intervene(p, self.gt, np.array([0]), 'h')
        self.assertAlmostEqual(iou3d(changed, self.gt, overlap)[0, 0], 1)

    def test_bottom_preserves_height_and_matches_center_oracle_pair_iou(self):
        for height in (1., 2., 3.):
            p = np.repeat(self.gt, 2, axis=0)
            p[0, 2], p[0, 5] = 4., height
            bottom = intervene(p, self.gt, np.array([0]), 'bottom')
            center = intervene(p, self.gt, np.array([0]), 'z')
            self.assertAlmostEqual(bottom[0, 2]-bottom[0, 5]/2,
                                   self.gt[0, 2]-self.gt[0, 5]/2)
            self.assertAlmostEqual(bottom[0, 2]-self.gt[0, 2], (height-2)/2)
            np.testing.assert_array_equal(bottom[0, [0, 1, 3, 4, 5, 6]], p[0, [0, 1, 3, 4, 5, 6]])
            np.testing.assert_array_equal(bottom[1], p[1])
            overlap = areas(p, self.gt)
            self.assertAlmostEqual(iou3d(bottom, self.gt, overlap)[0, 0],
                                   iou3d(center, self.gt, overlap)[0, 0])
            self.assertEqual(p[0, 2], 4.)

    def test_bottom_no_association(self):
        np.testing.assert_array_equal(intervene(self.gt, self.gt, np.array([-1]), 'bottom'), self.gt)

    def test_association_one_to_one_and_threshold(self):
        matrix = np.array([[.6, .1], [.9, .2]])
        np.testing.assert_array_equal(match(matrix, np.array([.9, .8]), .5), [0, -1])
        np.testing.assert_array_equal(match(matrix, np.array([.9, .8]), .7), [1, -1])

    def test_rotated_intersection_and_empty(self):
        a = np.array([[0., 0, 0, 2, 2, 2, 0]])
        b = a.copy()
        b[:, 6] = np.pi/4
        self.assertAlmostEqual(areas(a, b)[0, 0], 8*(np.sqrt(2)-1))
        b[:, 0] = 10
        self.assertEqual(areas(a, b)[0, 0], 0)
        self.assertEqual(iou3d(a[:0], b, areas(a[:0], b)).shape, (0, 1))
        np.testing.assert_array_equal(match(np.zeros((0, 1)), np.zeros(0), .7), [-1])

    def test_xy_and_unassociated_unchanged(self):
        p = np.repeat(self.gt, 2, axis=0)
        p[:, :2] += 1
        changed = intervene(p, self.gt, np.array([0]), 'xy')
        np.testing.assert_array_equal(changed[1], p[1])
        np.testing.assert_array_equal(changed[0, 2:], p[0, 2:])
        self.assertAlmostEqual(iou3d(changed[:1], self.gt, areas(changed[:1], self.gt))[0, 0], 1)

    def test_cuda_corner_margin_is_not_strict_clipping(self):
        a = np.array([0., 0, 0, 2, 2, 2, 0])
        b = a.copy()
        b[0] = .005
        strict = intersection(corners(a), corners(b))
        tolerant = areas(a[None], b[None])[0, 0]
        self.assertAlmostEqual(strict, 3.99)
        self.assertGreater(tolerant, strict)


if __name__ == '__main__':
    unittest.main()
