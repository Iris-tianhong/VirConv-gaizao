"""Portable G2 ablation tests, independent of the compiled detector ops."""
import unittest

import numpy as np
import torch

from .g2_pairs import make_pair, GRID, bank_report
from .g2_generator import Completion, GROUPS, fit_generator
from .g2_head import crop_observations, configure_detector
from .mini_train import seed_all
from .run_g2 import match


def example(seed):
    rng = np.random.RandomState(seed)
    box = np.array([15., 1., 0., 4., 2., 1.6, 0.])
    cloud = (rng.rand(500,3)-.5) * box[3:6]
    return make_pair(cloud, box, rng)


class G2Test(unittest.TestCase):
    def test_real_target_partition(self):
        for seed in (1, 42, 78):
            obs, n, target, hidden, size = example(seed)
            self.assertTrue(10 <= n <= 30)
            self.assertTrue((obs[n:] == 0).all())
            self.assertEqual(hidden.sum(), 216-n)
            self.assertEqual(set(map(tuple, obs[:n])), set(map(tuple, target[~hidden])))
            self.assertFalse(set(map(tuple, obs[:n])) & set(map(tuple, target[hidden])))
            np.testing.assert_array_equal(example(seed)[2], target)

    def test_budget_and_split(self):
        rows = [example(i) for i in range(6)]
        bank = dict(zip(('obs','count','target','hidden','size'),map(np.stack,zip(*rows))))
        bank.update(test=np.arange(6)>=4, keys=np.arange(18).reshape(6,3))
        self.assertEqual(bank_report(bank)['holdout_pairs'], 2)
        runs = [fit_generator(g, bank, torch.device('cpu'), smoke=True)[1] for g in GROUPS]
        match(*runs, ['parameters','updates','batch','order_hash','init_hash','hidden_to_observed_m'])
        bank['keys'][4,0] = bank['keys'][0,0]
        with self.assertRaisesRegex(ValueError, 'split'):
            bank_report(bank)

    def test_crops(self):
        rois = torch.tensor([1.,2.,0.,4.,2.,2.,np.pi/2], dtype=torch.float32).repeat(2, 2, 1)
        rois[:,1,0] = 30.
        points = torch.tensor([[0.,1.,3.,0.,.7],[1.,.5,2.,0.,1.],[0.,7.,8.,0.,0.]])
        obs, n = crop_observations(points, rois)
        self.assertEqual(n.tolist(), [1,0,1,0])
        torch.testing.assert_close(obs[0,0],torch.tensor([.25,0.,0.]),atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(obs[2,0],torch.tensor([0.,.25,0.]),atol=1e-6,rtol=1e-6)
        self.assertFalse(obs[:,1:].any())
        self.assertEqual(crop_observations(points.repeat(80,1),rois)[1].tolist(),[30,0,30,0])
        self.assertFalse(crop_observations(points[:0],rois)[0].any())

    def test_sampling_and_padding(self):
        obs = torch.randn(3,30,3)
        count = torch.tensor([0,1,15])
        masked = obs.clone()
        masked[torch.arange(30)[None]>=count[:,None]] = 77.
        for g in GROUPS:
            model = Completion(g)
            a = model(obs,count,torch.Generator().manual_seed(1))
            b = model(masked,count,torch.Generator().manual_seed(1))
            c = model(obs,count,torch.Generator().manual_seed(2))
            self.assertEqual(a.shape,(3,216,3))
            self.assertTrue(torch.equal(a,b))
            self.assertEqual(torch.equal(a,c), g=='G2-1')

    def test_fusion_and_rng(self):
        for group in GROUPS:
            seed_all(17)
            model = torch.nn.Module()
            model.roi_head = torch.nn.Linear(2,2)
            model.backbone = torch.nn.BatchNorm1d(2)
            gen = Completion(group)
            opt = configure_detector(model, gen)
            head = model.roi_head.train().surface
            self.assertFalse(gen.training or model.backbone.training)
            self.assertFalse(any(p.requires_grad for p in gen.parameters()))
            rois = torch.tensor([0.,0.,0.,4.,2.,2.,0.]).repeat(1,2,1)
            rois[0,1,0] = 20.
            features = torch.randn(2,216,96)
            grid = torch.from_numpy(GRID).expand(2,-1,-1) * rois[0,:,None,3:6]
            points = torch.tensor([[0.,0.,.2,0.,1.]])
            labels = dict(reg_valid_mask=torch.tensor([[1,0]]), rois=rois,
                          gt_iou_of_rois=torch.tensor([[.8,0.]]),
                          gt_of_rois_src=torch.nn.functional.pad(rois, (0,1)))
            state = torch.get_rng_state()
            out = head(features,grid,rois,labels,points)
            self.assertFalse(out.any())
            self.assertTrue(torch.equal(state,torch.get_rng_state()))
            (out.mean()+.2*labels['score_loss']).backward()
            self.assertFalse(any(p.grad is not None for p in gen.parameters()))
            self.assertGreater(head.fuse.weight.grad.norm().item(),0.)
            opt.step()
            head.eval()
            head.reset_stream(29)
            a = head(features,grid,rois,points=points)
            head.reset_stream(29)
            b = head(features,grid,rois,points=points)
            self.assertTrue(torch.equal(a,b))
            self.assertTrue(a[0].any())
            self.assertFalse(a[1].any())


if __name__ == '__main__':
    unittest.main()
