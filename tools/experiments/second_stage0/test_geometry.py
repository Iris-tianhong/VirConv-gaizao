import unittest
import numpy as np

from .geometry import scan_rings, split_points, inside


class GeometryTest(unittest.TestCase):
    def test_rings_before_fov(self):
        angle = np.linspace(.01, 2*np.pi-.01, 90)
        sweep = np.column_stack((np.cos(angle), np.sin(angle), angle*0, angle*0))
        pts = np.tile(sweep, (64, 1))
        rings = scan_rings(pts)
        np.testing.assert_array_equal(rings, np.repeat(np.arange(64), 90))
        self.assertEqual(int((rings % 4 == 0).sum()), 16*90)
        np.testing.assert_array_equal(scan_rings(pts[:-1500]), rings[:-1500])
        with self.assertRaises(ValueError):
            scan_rings(sweep)

    def test_group_membership(self):
        pts = np.array([[x, 0, 0, .5] for x in (42, 42, 42, 43, 46, 48, 21, 52, 42)])
        rings = np.array([0, 1, 2, 3, 5, 6, 7, 9, 8])
        ground = np.array([0, 0, 1, 0, 1, 0, 0, 1, 0], dtype=bool)
        boxes = [[42, 0, 0, 4, 2, 2, 0], [21, 0, 0, 4, 2, 2, 0],
                 [52, 0, 0, 4, 2, 2, 0]]
        args = (pts, rings, ground, boxes, ['Car', 'Car', 'Van'], '000012')
        masks, counts = split_points(*args)
        self.assertEqual(counts, [2, 0])
        for group, expected in [('E0', list(range(9))), ('E1', [0, 8]),
                                ('E2', [0, 1, 3, 8]), ('E3', [0, 4, 8])]:
            self.assertEqual(np.flatnonzero(masks[group]).tolist(), expected)
        np.testing.assert_array_equal(masks['E4'], split_points(*args)[0]['E4'])
        for b in np.unique(pts[:, 0] // 5):
            select = pts[:, 0] // 5 == b
            self.assertEqual(masks['E4'][select].sum(), masks['E2'][select].sum())
        self.assertTrue(masks['E4'][masks['E1']].all())

    def test_rotation(self):
        pts = np.array([[0., 1.8, 0], [1.8, 0, 0], [0, 0, 2]])
        self.assertEqual(inside(pts, [0, 0, 0, 4, 2, 2, np.pi/2]).tolist(),
                         [True, False, False])
