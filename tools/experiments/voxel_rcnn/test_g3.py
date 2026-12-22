"""CPU regression tests, including the AdamW path used by torch 1.8.1."""
import math
import tempfile
import unittest
from pathlib import Path

import torch

from .g3_head import GROUPS, N, far_axis, far_target, observations, shift
from .g3_train import pair, examples, correct, update
from .run_g3 import restore


class G3Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.b = torch.tensor([[20.,0.,0.,4.,2.,1.6,0.],
                               [20.,0.,0.,4.,2.,1.6,math.pi],
                               [0.,-20.,0.,4.,2.,1.6,math.pi/2]])
        self.prior = torch.rand(N,3)-.5

    def test_signed_face(self):
        b = self.b
        delta = torch.tensor([.4,.4,-.3])
        changed = shift(b,delta)
        def near(x):
            return x[:,:2]-.5*far_axis(x)*x[:,3:4]
        self.assertTrue(torch.allclose(near(b),near(changed),atol=1e-5))
        self.assertTrue(torch.allclose(far_target(b,changed),delta,atol=1e-5))
        self.assertTrue(torch.allclose(changed[0,:6],changed[1,:6],atol=1e-5))
        self.assertTrue(torch.equal(changed[:,4:],b[:,4:]))
        self.assertAlmostEqual(float(changed[2,1]),-19.85,places=5)

    def test_observations(self):
        points = torch.tensor([[0.,18.,0.,0.,0.],[0.,22.5,0.,0.,0.],
                               [0.,20.,0.,-.82,0.],[1.,20.,1.,0.,0.]])
        p, m = observations(points,self.b,torch.tensor([0,0,1]),2)
        self.assertEqual(m.sum(1).tolist(),[2,2,0])
        self.assertTrue(torch.allclose(p[0],p[1],atol=1e-5))
        self.assertEqual(p[0,1,0].item(),2.5)
        self.assertEqual(float(p[~m].abs().sum()),0.)

    def test_pair_and_gradients(self):
        heads, opt, _ = pair(self.prior,'cpu')
        box = self.b
        obs = torch.rand(3,64,3)-.5
        mask = torch.ones(3,64,dtype=torch.bool)
        mask[-1] = False
        inputs = (box, torch.ones(3)*.8, torch.randn(3,256), obs, mask)
        targets = (shift(box,torch.tensor([.5,.5,0.])), torch.tensor([.8,.8,0.]))
        for name in GROUPS:
            h = heads[name]
            self.assertEqual(h(*inputs)['delta'].abs().sum().item(),0.)
            for _ in range(3):
                stat = update(h,opt[name],inputs,targets)
            self.assertGreater(stat['decoder_grad'],0.)
            self.assertEqual(stat['positive'],2)
            self.assertEqual(stat['shape_loss']>0.,name=='G3-2')
            out = h(*inputs)
            self.assertEqual(out['delta'][-1].item(),0.)
            self.assertGreater(out['delta'][0].abs().item(),0.)
            if name=='G3-2':
                self.assertEqual(tuple(out['xyz'].shape),(3,N,3))
                grad = torch.autograd.grad(out['delta'].sum(),out['xyz'])[0]
                self.assertTrue(torch.isfinite(grad).all().item())
                self.assertGreater(float(grad.abs().sum()),0.)
            else:
                self.assertIsNone(out['xyz'])
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'pair.pth'
                torch.save(dict(model=h.state_dict(),optim=opt[name].state_dict()),path)
                ck = restore(path)
                h.load_state_dict(ck['model'],strict=True)
                opt[name].load_state_dict(ck['optim'])
                update(h,opt[name],inputs,targets)
                self.assertEqual(int(opt[name].state[h.output[-1].weight]['step']),4)

    def test_no_labels_or_scores_changed(self):
        heads,_,_ = pair(self.prior,'cpu')
        h = heads['G3-2']
        with torch.no_grad():
            h.output[-1].bias[12] = 6.
        b = dict(batch_box_preds=self.b[None].clone(),batch_cls_preds=torch.tensor([[[1.],[-3.],[1.]]]),
                 cls_preds_normalized=False, points=torch.tensor([[0.,20.,0.,0.,0.]]))
        f = torch.randn(3,256)
        idx,x = examples(b,f)
        new,change,_ = correct(b,h,idx,x)
        self.assertGreater(float(change[0,0]),0.)
        self.assertTrue(torch.equal(b['batch_box_preds'][0], self.b))
        self.assertTrue(torch.equal(new['batch_box_preds'][0,1:], self.b[1:]))
        self.assertTrue(new['batch_cls_preds'] is b['batch_cls_preds'])
        b['batch_cls_preds'].fill_(-10.)
        idx,x = examples(b,f)
        self.assertTrue(torch.equal(correct(b,h,idx,x)[0]['batch_box_preds'],b['batch_box_preds']))


if __name__ == '__main__':
    unittest.main()

