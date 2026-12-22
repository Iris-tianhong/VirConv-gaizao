import unittest

import torch

from .backbones import BACKBONES
from .lsnet import SKA
from .overlock import neighborhood
from .run import factor


class BEVTest(unittest.TestCase):
    def test_schedule(self):
        self.assertAlmostEqual(factor(300), 1.)
        self.assertAlmostEqual(factor(6000), .01)
        self.assertLess(factor(1800), factor(301))

    def test_ska(self):
        x = torch.randn(2, 16, 6, 7)
        w = torch.randn(2, 2, 9, 6, 7)
        ref = torch.zeros_like(x)
        padded = torch.nn.functional.pad(x, (1, 1, 1, 1))
        for c in range(16):
            for k in range(9):
                i, j = divmod(k, 3)
                ref[:, c] += padded[:, c, i:i+6, j:j+7] * w[:, c%2, k]
        self.assertTrue(torch.allclose(SKA()(x, w), ref, atol=2e-6))

    def test_neighborhood(self):
        v = torch.randn(2, 4, 3, 8, 9)
        a = torch.rand(2, 4, 8, 9, 25)
        actual = neighborhood(a, v, 5)
        for i, j in [(0, 0), (4, 4), (7, 8)]:
            y, x = min(max(i-2, 0), 3), min(max(j-2, 0), 4)
            ref = (v[..., y:y+5, x:x+5].flatten(-2)*a[:, :, None, i, j]).sum(-1)
            self.assertTrue(torch.allclose(actual[..., i, j], ref))

    def test_train_eval(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        for name, cls in BACKBONES.items():
            with self.subTest(name=name):
                net = cls().to(device)
                x = torch.randn(1, 256, 200, 176, device=device)
                opt = torch.optim.AdamW(net.parameters(), lr=.0003)
                y = net({'spatial_features': x})['st_features_2d']
                self.assertEqual(x.shape, y.shape)
                y.square().mean().backward()
                self.assertTrue(all(p.grad is not None for p in net.parameters()))
                norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 10.))
                self.assertTrue(0 < norm < float('inf'))
                opt.step()
                with torch.no_grad():
                    z = net.eval()({'spatial_features': x})['st_features_2d']
                    self.assertEqual(x.shape, z.shape)
                    self.assertTrue(torch.isfinite(z).all().item())
                del net, opt, x, y, z
