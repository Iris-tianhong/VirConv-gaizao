import unittest
from types import SimpleNamespace

import numpy as np

from ..second_stage0.geometry import split_points
from .geometry import GROUPS, select, variants


class Stage0BTest(unittest.TestCase):
    def setUp(self):
        # Camera Z along LiDAR X. Nonzero translation and stereo baseline.
        self.cal = SimpleNamespace(
            R0=np.eye(3),
            V2C=np.array([[0., -1, 0, .3], [0., 0, -1, .1], [1., 0, 0, -.2]]),
            P2=np.array([[720., 0, 600, 48], [0, 720, 180, -.4], [0, 0, 1, .002]]))
        self.cars = np.array([[x, 0, 0, 4, 2, 2, 0] for x in [10., 20., 40., 55.]])
        self.pts = np.array([[x, y, 0, .8] for x in [10, 20, 40, 55]
                             for y in np.linspace(-.9, .9, 24)], dtype=np.float32)
        self.rings = np.arange(len(self.pts)) % 4
        self.base = self.rings == 0
        self.ground = np.arange(len(self.pts)) % 24 == 1
        self.masks, self.owner, self.counts = select(self.pts, self.base, self.ground, self.cars)
        self.out = {g: x for g, x, _, _ in self.generate(GROUPS)}

    def generate(self, groups):
        return variants(self.pts, self.masks, self.owner, self.cal, '000014', 1024, groups)

    def test_reference_and_intervals(self):
        old, counts = split_points(self.pts, self.rings, self.ground, self.cars,
                                   ['Car']*4, '000014')
        self.assertEqual(counts, self.counts)
        for g, e in [('F0', 'E1'), ('F1', 'E2')]:
            np.testing.assert_array_equal(self.out[g], self.pts[old[e]])
        for g, xs in [('F2', [20]), ('F3', [20, 40, 55]), ('F4', [10, 20, 40, 55])]:
            keep = self.base | (np.isin(self.pts[:, 0], xs) & ~self.ground)
            np.testing.assert_array_equal(self.out[g], self.pts[keep])

    def test_nested_and_replay(self):
        prev = set(map(tuple, self.out['F0']))
        for g in ('H1', 'H2', 'H3', 'H4', 'F1'):
            cur = set(map(tuple, self.out[g]))
            self.assertTrue(prev <= cur)
            prev = cur
        for g, data, _, _ in self.generate(('G3C', 'H3', 'G2P')):
            np.testing.assert_array_equal(data, self.out[g])

    def test_ray_and_intensity(self):
        def project(points):
            xyz = points[:, :3] @ self.cal.V2C[:, :3].T + self.cal.V2C[:, 3]
            uv = xyz @ self.cal.P2[:, :3].T + self.cal.P2[:, 3]
            return uv[:, :2] / uv[:, 2:3]

        ref = self.out['F1']
        ids = self.owner[self.masks['F1']]
        for g in ('G1P', 'G1C', 'G5P', 'G5C'):
            noisy = self.out[g]
            np.testing.assert_allclose(project(noisy), project(ref), atol=1e-5, rtol=0)
            np.testing.assert_array_equal(noisy[ids < 0], ref[ids < 0])
            np.testing.assert_array_equal(noisy[:, 3], ref[:, 3])
            dz = noisy[:, 0] - ref[:, 0]
            if g.endswith('C'):
                for i in (2, 3):
                    self.assertLess(np.ptp(dz[ids == i]), 1e-5)
                self.assertNotEqual(dz[ids == 2][0], dz[ids == 3][0])
            else:
                self.assertGreater(np.ptp(dz[ids == 2]), .01)
        zeroed = self.out['I0']
        np.testing.assert_array_equal(zeroed[:, :3], ref[:, :3])
        np.testing.assert_array_equal(zeroed[ids < 0], ref[ids < 0])
        self.assertFalse(zeroed[ids >= 0, 3].any())

    def test_empty_and_clipping(self):
        self.masks, self.owner, _ = select(self.pts, self.base, self.ground, [])
        for _, data, lost, _ in self.generate(GROUPS):
            self.assertEqual(lost, 0)
            np.testing.assert_array_equal(data, self.pts[self.base])
        self.pts[:, 0] = 70.39
        cars = [[70., 0, 0, 4, 2, 2, 0]]
        self.masks, self.owner, _ = select(self.pts, self.base, self.ground, cars)
        _, data, lost, _ = next(self.generate(['G5P']))
        self.assertGreater(lost, 0)
        self.assertEqual(len(data)+lost, int(self.masks['F1'].sum()))
        self.assertTrue((data[:, 0] < 70.4).all())
