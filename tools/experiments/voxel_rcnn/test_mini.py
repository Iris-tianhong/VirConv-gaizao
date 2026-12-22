"""Standalone PyTorch checks. No compiled pcdet extensions needed."""
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import diagnostics as diag
from . import run_mini
from .mini_train import setup, train_step, seed_all
from .surface import local, world, mirror_targets, shape_loss


class MiniTest(unittest.TestCase):
    def test_mirror_in_gt_not_proposal(self):
        gt = torch.tensor([[3., 2., 1., 4., 2., 2., math.pi/2]])
        roi = torch.tensor([[3., 1., 1., 4., 2., 2., -.3]])
        p = torch.tensor([[2.5, 3., 1.], [10., 10., 10.]])
        target, valid = mirror_targets(p, gt, roi)
        restored = world(target, roi)[valid]
        self.assertTrue(torch.allclose(restored, torch.tensor([[2.5, 3., 1.], [3.5, 3., 1.]])))
        self.assertTrue(torch.allclose(local(world(target, roi), roi), target, atol=1e-5))

    def test_positive_only_and_unsupported(self):
        pred = torch.zeros(2, 2, 3, 3, requires_grad=True)
        roi = torch.tensor([0., 0., 0., 4., 2., 2., 0.]).repeat(2, 2, 1)
        target = dict(rois=roi, gt_of_rois_src=roi, reg_valid_mask=torch.tensor([[1, 0], [1, 0]]))
        loss, count = shape_loss(pred, target, torch.tensor([[0., 1., 0., 0., 1.]]))
        self.assertEqual(count, 1)
        self.assertAlmostEqual(loss.item(), 1)
        loss.backward()
        self.assertGreater(pred.grad[0, 0].abs().sum(), 0)
        self.assertEqual(pred.grad[0, 1].abs().sum()+pred.grad[1].abs().sum(), 0)
        loss, count = shape_loss(pred, target, torch.empty(0, 5))
        self.assertEqual(count, 0)
        self.assertEqual(loss.item(), 0)

    def test_mini_update_and_freeze(self):
        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(96, 256)

            def forward(self, batch):
                f = batch['f']
                shared = self.fc(f.mean(1))
                targets = dict(batch['t'])
                if hasattr(self, 'surface'):
                    shared = shared + self.surface(f, batch['grid'], targets['rois'], targets, batch['points'])
                self.forward_ret_dict = targets
                self.loss = (shared - 1.).square().mean()

            def get_loss(self):
                return self.loss, {}

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        initial = {}
        for group in run_mini.GROUPS:
            seed_all(666)
            model = torch.nn.Module()
            model.backbone = torch.nn.BatchNorm1d(1)
            model.roi_head = Head()
            model.module_list = [model.roi_head]
            model.to(device)
            opt = setup(model, group)
            self.assertFalse(model.backbone.training or model.backbone.weight.requires_grad)
            if group == 'G0':
                self.assertIsNone(opt)
                continue
            head = model.roi_head.train()
            seed_all(777)
            rois = torch.tensor([0., 0., 0., 4., 2., 2., 0.], device=device).repeat(1, 2, 1)
            batch = dict(f=torch.randn(2, 216, 96, device=device), grid=torch.rand(2, 216, 3, device=device),
                         t=dict(rois=rois, gt_of_rois_src=torch.nn.functional.pad(rois, (0, 1)),
                                gt_iou_of_rois=torch.tensor([[.8, .0]], device=device),
                                reg_valid_mask=torch.tensor([[1, 0]], device=device)),
                         points=torch.tensor([[0., 1., .5, 0., .7]], device=device))
            first = train_step(model, batch, opt)
            initial[group] = head.loss.item()
            if group == 'G0-FT':
                continue
            self.assertEqual(first['residual_norm'], 0.)
            self.assertGreater(first['fusion_grad'], 0.)
            second = train_step(model, batch, opt)
            self.assertGreater(second['residual_norm'], 0.)
            self.assertGreater(head.surface.score.weight.grad.abs().sum(), 0.)
            if group == 'G1-B':
                self.assertEqual(second['supported'], 1)
                self.assertGreater(head.surface.offset[-1].weight.grad.abs().sum(), 0.)
            else:
                self.assertIsNone(head.surface.offset)
                self.assertNotIn('surface_loss', second)
        self.assertEqual(len(set(initial.values())), 1)

    def test_thresholds_and_matching(self):
        self.assertEqual([diag.points_bin(x) for x in [0, 1, 5, 6, 15, 16, 30, 31, 50, 51]],
                         ['0', '1-5', '1-5', '6-15', '6-15', '16-30', '16-30', '31-50', '31-50', '51+'])
        self.assertEqual(diag.distance_bin(50), '50-70.4')
        self.assertEqual(diag.distance_bin(70.41), 'outside')
        self.assertEqual(diag.assign(np.ones((2, 1)), np.array([.4, .7]), .7), {1: 0})
        self.assertEqual(diag.diagnostic_ap([(.9, 1)], 2), 50.)
        self.assertEqual(diag.diagnostic_ap([(.9, 1), (.9, 0)], 1), 50.)

    def test_stage_reasons_and_pairs(self):
        n = 5
        ann = dict(name=np.array(['Car']*n), index=np.arange(n), gt_boxes_lidar=np.ones((n, 7)),
                   num_points_in_gt=np.arange(n), occluded=np.arange(n)%3, difficulty=np.ones(n))
        stage = dict(frame_id='abc', roi=np.ones((n, 7)), refined=np.ones((n, 7)),
                     scores=np.array([.9, .1, .3, .5, .4]), roi_scores=np.ones(n),
                     final_ids=np.array([0, 4]))
        mat = np.vstack([np.diag([.65, .6, .6, .1, .8]), np.diag([.8, .8, .8, .1, .6])])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            metrics, rows, fp = diag.diagnose(folder, [stage], [dict(annos=ann)], lambda a,b: mat)
            self.assertEqual([r['reason'] for r in rows],
                             ['hit', 'low_score', 'nms', 'weak_or_no_roi', 'localization'])
            self.assertEqual((metrics['refine_up70'], metrics['refine_down70']), (3, 1))
            self.assertEqual(len(fp['abc']), 1)
            old = [dict(r) for r in rows]
            old[0].update(hit=0, final_iou=.5)
            pair = diag.compare(folder, 'base', (old, {}), (rows, fp))
            self.assertEqual([pair[k] for k in ['new_fp','rescued','up70','lost']], [1,1,1,0])

    def test_cache_replay(self):
        class DS:
            sample_id_list = ['000001']
            kitti_infos = [dict(annos=dict(name=np.array(['Car']), index=np.array([0]),
                               gt_boxes_lidar=np.ones((1, 7)), num_points_in_gt=[1],
                               occluded=[0], difficulty=[0]))]

        def fake_infer(ds, model, n, capture):
            rois = torch.ones(1, 100, 7)
            batch = dict(rois=rois, batch_box_preds=rois, batch_cls_preds=torch.zeros(1, 100, 1),
                         cls_preds_normalized=False, roi_scores=torch.zeros(1, 100))
            result = dict(frame_id='000001', boxes_lidar=np.ones((1, 7)), score=np.array([.5]))
            capture('000001', batch, result)
            return [result]

        with tempfile.TemporaryDirectory() as tmp, patch.object(run_mini, 'infer', side_effect=fake_infer) as f, \
                patch.object(run_mini, 'diagnose', side_effect=lambda *a: diag.diagnose(*a, iou=lambda a,b: np.ones((len(a), len(b))))), \
                patch.object(torch.cuda, 'reset_peak_memory_stats'), patch.object(torch.cuda, 'max_memory_allocated', return_value=0):
            a = run_mini.evaluate(Path(tmp), DS(), torch.nn.Identity(), dict(frames=1), {}, True)
            b = run_mini.evaluate(Path(tmp), DS(), None, dict(frames=1), {}, True)
            self.assertEqual(f.call_count, 1)
            self.assertEqual(a[0], b[0])
            with self.assertRaises(ValueError):
                run_mini.evaluate(Path(tmp), DS(), None, dict(frames=1, wrong=True), {}, True)


if __name__ == '__main__':
    unittest.main()
