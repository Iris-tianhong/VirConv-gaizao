import unittest
import tempfile
from pathlib import Path
import numpy as np
from .ground_probe_data import ground_tokens, partition, shuffled_ground
from .ground_probe import cached_ground

try:
    import torch
except ImportError:
    torch = None


class GeometryTests(unittest.TestCase):
    def test_cached_mask_and_mismatch(self):
        raw = np.arange(12, dtype=np.float32).reshape(3, 4)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'frame.npz'
            np.savez(str(path), ground_mask=np.array([True, False, True]), ground_idx=np.array([2, 0]))
            np.testing.assert_array_equal(cached_ground(path, raw), raw[[0, 2]])
            np.savez(str(path), ground_mask=np.array([True, False, True]), ground_idx=np.array([0, 1]))
            with self.assertRaises(ValueError):
                cached_ground(path, raw)
            np.savez(str(path), ground_mask=np.array([True, False]))
            with self.assertRaises(ValueError):
                cached_ground(path, raw)

    def test_ring_coordinates_and_no_input_mutation(self):
        boxes = np.array([[60., 0, 0, 4, 2, 2, 0]])
        points = np.array([[60., 0, -1], [60, 2, -1], [65, 0, -1], [80, 0, -1]])
        original = points.copy()
        tokens, mask = ground_tokens(boxes, points)
        self.assertEqual(mask.sum(), 2)
        np.testing.assert_array_equal(tokens[mask][:, 2], [0, 0])
        np.testing.assert_array_equal(points, original)

    def test_rigid_transform_invariance(self):
        boxes = np.array([[10., 0, 0, 4, 2, 2, 0]])
        points = np.array([[10., 2, -1], [15, 0, -1], [10, -3, -1]])
        a, ma = ground_tokens(boxes, points)
        boxes[0, :2] = [0, 10]
        boxes[0, 6] = np.pi/2
        points[:, :2] = points[:, :2].dot(np.array([[0., 1], [-1, 0]]))
        b, mb = ground_tokens(boxes, points)
        np.testing.assert_array_equal(ma, mb)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_empty_and_partition(self):
        t, m = ground_tokens(np.array([[0., 0, 0, 4, 2, 2, 0]]), np.zeros((0, 3)))
        self.assertEqual(m.sum(), 0)
        self.assertTrue(np.isfinite(t).all())
        self.assertEqual(partition('000001'), partition('000001'))
        self.assertEqual({partition(str(i)) for i in range(100)}, {'fit', 'tune'})

    def test_shuffle_same_band_valid_gate(self):
        boxes = np.zeros((4, 7)); boxes[:, 0] = [10, 20, 55, 60]
        tokens = np.repeat(np.arange(4)[:, None, None], 64*4, axis=1).reshape(4, 64, 4).astype(float)
        mask = np.ones((4, 64), bool); mask[3] = False
        t, m, n = shuffled_ground(tokens, mask, boxes)
        self.assertEqual(n, 2)
        np.testing.assert_array_equal(t[:, 0, 0], [1, 0, 2, 3])
        np.testing.assert_array_equal(m.sum(1) >= 3, mask.sum(1) >= 3)


@unittest.skipIf(torch is None, 'PyTorch required; run these tests on server')
class ProbeTests(unittest.TestCase):
    def inputs(self):
        return (torch.randn(4, 16), torch.tensor([[10., 0, 0, 4, 2, 2, 0]]).repeat(4, 1),
                torch.randn(4, 64, 4), torch.ones(4, 64, dtype=torch.bool))

    def test_initial_identity_and_invalid_fallback(self):
        from .ground_probe_model import ZProbe
        net = ZProbe(16)
        args = self.inputs()
        self.assertTrue(torch.equal(net(*args), torch.zeros(4)))
        with torch.no_grad():
            net.output[-1].bias.fill_(1.)
        args[-1][0] = False
        output = net(*args)
        self.assertEqual(output[0].item(), 0.)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue((output.abs() <= .3).all())

    def test_vehicle_ignores_ground_and_padding_ignored(self):
        from .ground_probe_model import ZProbe
        net = ZProbe(16)
        with torch.no_grad():
            net.output[-1].weight.fill_(.01)
        f, b, t, m = self.inputs()
        a = net(f, b, t, m, False)
        self.assertTrue(torch.equal(a, net(f, b, t+100, m, False)))
        m[:, 10:] = False
        a = net(f, b, t, m)
        t[:, 10:] += 100
        torch.testing.assert_close(a, net(f, b, t, m))

    def test_backward_finite(self):
        from .ground_probe_model import ZProbe
        for mode in (False, True):
            net = ZProbe(16)
            optimizer = torch.optim.Adam(net.parameters(), lr=.001)
            args = self.inputs()
            for _ in range(3):
                loss = ((net(*args, use_ground=mode)-.1)**2).mean()
                optimizer.zero_grad(); loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
                optimizer.step()
            self.assertTrue(torch.isfinite(net(*args, use_ground=mode)).all())


if __name__ == '__main__':
    unittest.main()
