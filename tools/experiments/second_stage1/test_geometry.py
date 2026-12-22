import unittest
from types import SimpleNamespace
import numpy as np

from .geometry import H, W, project, crop, sparse16, compare_frame, depth_metrics


class TestStage1(unittest.TestCase):
    def setUp(self):
        self.cal = SimpleNamespace(R0=np.eye(3),
            V2C=np.array([[0., -1, 0, 0], [0., 0, -1, 0], [1., 0, 0, 0]]),
            P2=np.array([[720., 0, 610, 46.], [0, 720, 180, .25], [0, 0, 1, .002]]))
        self.shape = (375, 1242)
        angle = np.linspace(.01, 2*np.pi-.01, 80)
        sweep = np.column_stack([10*np.cos(angle), 10*np.sin(angle), angle*0, angle*0])
        self.raw = np.tile(sweep, (64, 1)).astype(np.float32)
        self.ids = np.array([0, 80, 160, 240, 400, 480, 560])
        self.raw[self.ids] = [[45, .7, 0, .8], [45, .4, 0, .9], [25, .55, 0, .5],
                             [45, .7, 0, .6], [46, .4, 0, .2], [45, .1, 0, .2],
                             [45, .85, 0, .7]]
        self.pts = self.raw[self.ids].copy()
        self.base = np.arange(len(self.ids)) == 0
        self.ground = np.arange(len(self.ids)) == 5
        self.cars = np.array([[45., 0, 0, 4, 2, 2, 0], [25., 0, 0, 4, 2, 2, 0]])
        self.px, self.z = project(self.cal, self.shape, self.pts)

    def evaluate(self, depth):
        return compare_frame(self.cal, self.shape, self.raw, self.pts, self.base,
                             self.ground, self.cars, depth)

    def test_inputs(self):
        self.assertEqual(crop(self.shape), (23, 13))
        a = sparse16(self.cal, self.shape, self.raw)
        self.assertEqual(a.ravel()[self.px[0]], 45.)
        self.raw[self.ids[1:], 0] += 3
        np.testing.assert_array_equal(a, sparse16(self.cal, self.shape, self.raw))

    def test_matching(self):
        depth = np.zeros((H, W), np.float32)
        depth.ravel()[self.px[[1, 2, 5, 6]]] = self.z[[1, 2, 5, 6]]
        groups, counts, log, _, _ = self.evaluate(depth)
        self.assertEqual(counts, [1, 0])
        self.assertEqual(log['P3'], (5, 3, 3, 0, 3))
        for i in '123':
            np.testing.assert_allclose(groups['P'+i], groups['O'+i], atol=1e-5)
        for data in groups.values():
            self.assertEqual(data.shape[1], 4)
            np.testing.assert_array_equal(data[0], self.pts[0])
            self.assertFalse(data[1:, 3].any())

    def test_depth_and_clipping(self):
        depth = np.zeros((H, W), np.float32)
        depth.ravel()[self.px[[1, 2, 6]]] = [46., 80., 44.]
        groups, counts, log, errors, instances = self.evaluate(depth)
        self.assertEqual(log['P2'][-2:], (1, 0))
        self.assertEqual(log['O2'][-2:], (0, 1))
        self.assertEqual(len(groups['P1']), 3)
        q, z = project(self.cal, self.shape, groups['P1'][1:])
        np.testing.assert_array_equal(q, self.px[[1, 6]])
        np.testing.assert_allclose(z, [46., 44.])
        stats = depth_metrics([errors['far']], instances[:1])
        self.assertEqual(stats['rmse_m'], 1.)
        self.assertEqual(stats['residual_rms_m'], 1.)
        self.assertEqual(stats['offset_rms_m'], 0.)
        self.assertEqual(stats['gt_50cm'], 1.)

    def test_no_car(self):
        self.cars = np.empty((0, 7))
        groups, _, _, errors, _ = self.evaluate(np.ones((H, W), np.float32))
        for data in groups.values():
            np.testing.assert_array_equal(data, self.pts[self.base])
        self.assertEqual(depth_metrics([errors['far']], [])['valid'], 0)
