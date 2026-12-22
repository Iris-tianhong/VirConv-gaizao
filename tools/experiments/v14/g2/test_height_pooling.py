"""CPU checks for G2-B1; load the head without importing CUDA detector modules."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

spec = importlib.util.spec_from_file_location(
    'ground_head_test', str(Path(__file__).absolute().parents[3]/'pcdet/models/detectors/ground_head.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
GroundHead = module.GroundHead


class HeightPoolingTest(unittest.TestCase):
    def head(self, pooling='mean_z_stats'):
        return GroundHead(2, [.05, .05, .05], [0, 0, -3, .8, .8, 1], pooling)

    def sparse(self):
        return SimpleNamespace(
            spatial_shape=[20, 4, 4],
            indices=torch.tensor([[0,0,1,1], [0,2,1,1], [0,3,2,2], [1,4,1,1]]),
            features=torch.tensor([[1.,3.], [3.,5.], [7.,9.], [11.,13.]], requires_grad=True))

    def test_meter_coordinates_std_empty_and_batch_separation(self):
        sparse = self.sparse()
        bev, active = self.head().pool_bev(sparse, 2)
        self.assertEqual(tuple(bev.shape), (2, 4, 4, 4))
        torch.testing.assert_close(bev[0,1,1], torch.tensor([2.,4.,-2.775,.2]))
        torch.testing.assert_close(bev[0,2,2], torch.tensor([7.,9.,-2.375,0.]))
        torch.testing.assert_close(bev[1,1,1], torch.tensor([11.,13.,-2.175,0.]))
        self.assertTrue(torch.equal(bev[~active], torch.zeros_like(bev[~active])))
        # Explicitly derive the receptive-field origin through both k3/s2/p1 layers.
        origin, stride = .5, 1
        for _ in range(2):
            origin += ((3-1)/2-1)*stride
            stride *= 2
        self.assertEqual(self.head().z_origin, -3+origin*.05)
        self.assertEqual(self.head().z_step, stride*.05)

    def test_g1_initialization_and_rng_are_preserved(self):
        torch.manual_seed(666)
        old = self.head('mean')
        old_rng = torch.get_rng_state()
        torch.manual_seed(666)
        new = self.head()
        self.assertTrue(torch.equal(old_rng, torch.get_rng_state()))
        self.assertEqual(set(old.state_dict()), set(new.state_dict()))
        self.assertTrue(torch.equal(old.predict[0].weight, new.predict[0].weight[:,:2]))
        self.assertEqual(new.predict[0].weight[:,2:].count_nonzero().item(), 0)
        self.assertTrue(torch.equal(old.predict[2].weight, new.predict[2].weight))
        sparse = self.sparse()
        original_bev, original_active = old.pool_bev(sparse, 2)
        bev, active = new.pool_bev(sparse, 2)
        self.assertTrue(torch.equal(original_bev, bev[:,:,:,:2]))
        self.assertTrue(torch.equal(original_active, active))
        torch.testing.assert_close(old.predict(original_bev.permute(0,3,1,2)),
                                   new.predict(bev.permute(0,3,1,2)))
        # The default G1 head still accepts an unchanged G1 state dict strictly.
        self.head('mean').load_state_dict(old.state_dict(), strict=True)

    def test_forward_backward_and_no_labels(self):
        head, sparse = self.head(), self.sparse()
        with torch.no_grad():
            for parameter in head.parameters():
                parameter.fill_(.1)
            head.predict[0].weight[:,2:].zero_()
        labels = torch.tensor([[0.,.3,.3,-1.,50.], [1.,.3,.3,-1.,50.]])
        loss, metrics, _, _ = head(sparse, labels, 2, torch.ones(2))
        self.assertEqual(metrics['ground/50_reachable'], 2)
        loss.backward()
        self.assertTrue(torch.isfinite(sparse.features.grad).all())
        self.assertGreater(sparse.features.grad.abs().sum().item(), 0)
        self.assertGreater(head.predict[0].weight.grad[:,2:].abs().sum().item(), 0)
        head.zero_grad()
        loss, _, _, _ = head(sparse, torch.empty((0,5)), 2)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        empty = SimpleNamespace(spatial_shape=[20,4,4], indices=torch.empty((0,4),dtype=torch.long),
                                features=torch.empty((0,2)))
        bev, active = head.pool_bev(empty, 2)
        self.assertTrue(torch.isfinite(bev).all())
        self.assertEqual(active.count_nonzero().item(), 0)


if __name__ == '__main__':
    unittest.main()
