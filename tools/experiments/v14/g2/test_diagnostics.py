"""CPU tests for fixed-population interventions, independent gradients and matching."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .diagnose import ablate_input, array_hash, collect_ground, gradients, validate_comparison
from .diagnostic_metrics import (detection_rows, detection_summary, gradient_stats,
                                ground_summary, paired_detection, score_match)


spec = importlib.util.spec_from_file_location(
    'diagnostic_ground_head', str(Path(__file__).absolute().parents[3]/'pcdet/models/detectors/ground_head.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class DiagnosticsTest(unittest.TestCase):
    def test_b1_detach_comparison_protocol(self):
        def cfg(detach=False, pooling='mean_z_stats', weight=.05):
            model = dict(GROUND_POOLING=pooling, GROUND_WEIGHT=weight)
            if detach:
                model['GROUND_DETACH_FEATURES'] = True
            return SimpleNamespace(MODEL=model, DATA_CONFIG={'same_data': True})
        a, b = cfg(), cfg(True)
        self.assertEqual(validate_comparison([a, b], 'b1_detach', ['detection']), ('b1', 'detach'))
        self.assertNotIn('GROUND_DETACH_FEATURES', a.MODEL)
        self.assertTrue(b.MODEL['GROUND_DETACH_FEATURES'])
        for models, tasks in (([b, a], ['detection']), ([a, b], ['gradients']),
                              ([a, b], ['inputs', 'detection']), ([a, cfg(True, weight=.1)], ['detection']),
                              ([cfg(pooling='mean'), b], ['detection'])):
            with self.assertRaises(ValueError):
                validate_comparison(models, 'b1_detach', tasks)

    def test_original_comparison_stays_separate_from_detach(self):
        a = SimpleNamespace(MODEL={'GROUND_WEIGHT': .05}, DATA_CONFIG={})
        b = SimpleNamespace(MODEL={'GROUND_WEIGHT': .05, 'GROUND_POOLING': 'mean_z_stats'}, DATA_CONFIG={})
        self.assertEqual(validate_comparison([a, b], 'semclean_b1', ['inputs', 'gradients', 'detection']), ('semclean', 'b1'))
        b.MODEL['GROUND_DETACH_FEATURES'] = True
        with self.assertRaises(ValueError):
            validate_comparison([a, b], 'semclean_b1', ['detection'])

    def test_gradient_driver_no_update_and_separate_losses(self):
        class Backbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.real_conv = torch.nn.Linear(2, 2)
                for i in (1, 2, 3):
                    setattr(self, 'vir_conv'+str(i), torch.nn.Linear(2, 2))
                self.vir_conv1 = torch.nn.Sequential(self.vir_conv1, torch.nn.BatchNorm1d(2), torch.nn.Dropout(.5))
                self.layer_discard_rate = .15

            def forward(self, batch):
                feat = torch.ones(2, 2)
                for i in (1, 2, 3):
                    feat = getattr(self, 'vir_conv'+str(i))(feat)
                batch['multi_scale_3d_features_mm'] = {'x_conv3': SimpleNamespace(
                    spatial_shape=[20, 4, 4], indices=torch.tensor([[0, 0, 1, 1], [0, 2, 1, 1]]), features=feat)}
                batch['fake_det'] = feat.sum()+self.real_conv(torch.ones(1, 2)).sum()
                return batch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone_3d = Backbone()
                self.ground_head = module.GroundHead(2, [.05]*3, [0, 0, -3, .8, .8, 1], 'mean_z_stats')
                self.dense_head = torch.nn.Module()
                self.roi_head = torch.nn.Module()
                self.dense_head.forward_ret_dict = {}
                self.roi_head.forward_ret_dict = {}
                self.module_list = [self.backbone_3d, self.capture]

            def capture(self, batch):
                self.det = batch['fake_det']
                return batch

            def get_training_loss(self):
                return self.det, {}, {}

        class Dataset:
            def __getitem__(self, index):
                return {}

            def collate_batch(self, samples):
                return dict(frame_id=np.array(['000001']), batch_size=1,
                            transform_param=torch.tensor([[[0., 0., 1.]]]),
                            ground_points=torch.tensor([[0., .3, .3, -1., 50.]]))

        torch.manual_seed(8)
        model = Model()
        original = {k: v.clone() for k, v in model.state_dict().items()}
        args = SimpleNamespace(gradient_batch_size=1, gradient_batches=1, seed=666)
        # Only replace the GPU transfer boundary; use actual head, autograd and driver.
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            fake_models = SimpleNamespace(load_data_to_gpu=lambda batch: None)
            with patch.dict(sys.modules, {'pcdet.models': fake_models}):
                signatures = gradients(model, Dataset(), SimpleNamespace(MODEL=SimpleNamespace(GROUND_WEIGHT=.05)),
                                       args, out, SimpleNamespace(info=lambda *args: None), [0])
            self.assertEqual(signatures[0]['frames'], ['000001'])
            self.assertTrue((out/'gradient_batches.csv').exists())
            self.assertEqual(len(json.loads((out/'gradient_inputs.json').read_text())), 1)
        for k, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, original[k]), k)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_ablation_preserves_support_targets_and_unselected_channels(self):
        head = module.GroundHead(2, [.05]*3, [0, 0, -3, .8, .8, 1], 'mean_z_stats').eval()
        head.export_samples = True
        sparse = SimpleNamespace(spatial_shape=[20, 4, 4],
                                 indices=torch.tensor([[0, 0, 1, 1], [0, 2, 1, 1]]),
                                 features=torch.tensor([[1., 3.], [3., 5.]], requires_grad=True))
        labels = torch.tensor([[0., .3, .3, -1., 50.], [0., .7, .7, -1., 50.]])
        with torch.no_grad():
            head(sparse, labels, 1)
            original = {k: v.copy() for k, v in head.audit_samples.items()}
            bev, active = head.pool_bev(sparse, 1)
            value = bev.permute(0, 3, 1, 2)
            before = value.clone()
            for variant in ('no_z', 'no_features', 'z_mean_only'):
                changed = ablate_input(value, variant, 2)
                self.assertTrue(torch.equal(value, before))
                self.assertEqual(changed.permute(0, 2, 3, 1)[~active].count_nonzero().item(), 0)
                hook = head.predict.register_forward_pre_hook(lambda m, args: (changed,))
                try:
                    head(sparse, labels, 1)
                finally:
                    hook.remove()
                for key in ('labels', 'reachable', 'same'):
                    np.testing.assert_array_equal(head.audit_samples[key], original[key])
                if variant == 'no_z':
                    self.assertTrue(torch.equal(changed[:, :2], value[:, :2]))
                else:
                    self.assertTrue(torch.equal(changed[:, 2], value[:, 2]))

    def test_mask_counts_distance_and_scale(self):
        audit = dict(labels=np.array([[0, 0, 0, 1, 29.9], [0, 0, 0, 1, 30],
                                      [0, 0, 0, 1, 50], [0, 0, 0, 1, 70.4]]),
                     prediction=np.array([3, 5, 7, 100]), reachable=np.array([True, False, True, True]))
        parts = {}
        collect_ground(parts, 'full', audit, np.array([2.]))
        rows = ground_summary(parts)
        self.assertEqual([r['count'] for r in rows], [1, 0, 1])
        self.assertEqual(rows[0]['mae'], 1.)
        self.assertEqual(rows[2]['mae'], 3.)
        self.assertIsNone(rows[1]['mae'])

    def test_independent_gradients_weight_and_unused(self):
        p = torch.tensor([2., 3.], requires_grad=True)
        unused = torch.tensor(1., requires_grad=True)
        lg, ld = p[0]-p[1], 2*p[0]+p[1]
        g = torch.autograd.grad(lg, [p, unused], retain_graph=True, allow_unused=True)
        d = torch.autograd.grad(ld, [p, unused], allow_unused=True)
        stats = gradient_stats(g, d, .05)
        self.assertAlmostEqual(stats['cosine'], 1/np.sqrt(10))
        self.assertAlmostEqual(stats['weighted_ratio'], .05*np.sqrt(2/5))
        self.assertEqual(stats['ground_connected'], 1)
        self.assertIsNone(p.grad)

    def test_disconnected_and_zero_gradient_are_distinguished(self):
        stats = gradient_stats([torch.zeros(2), None], [torch.ones(2), None], .05)
        self.assertEqual(stats['ground_connected'], 1)
        self.assertEqual(stats['ground_norm'], 0)
        self.assertIsNone(stats['cosine'])
        self.assertIsNone(gradient_stats([None], [None], .05)['weighted_ratio'])
        with self.assertRaises(ValueError):
            gradient_stats([torch.tensor(float('nan'))], [None], .05)

    def test_score_order_duplicate_and_empty_matching(self):
        np.testing.assert_array_equal(score_match(np.array([[.9, .8], [.95, .1]]), [.8, .9], .7), [1, 0])
        np.testing.assert_array_equal(score_match(np.array([[.8], [.9]]), [.9, .8], .7), [0])
        np.testing.assert_array_equal(score_match(np.empty((0, 2)), [], .7), [-1, -1])
        self.assertEqual(len(score_match(np.empty((1, 0)), [1.], .7)), 0)

    def test_iou_boundary_ties_and_nonfinite(self):
        np.testing.assert_array_equal(score_match(np.array([[.7], [.7]]), [.8, .8], .7), [0])
        with self.assertRaises(ValueError):
            score_match(np.array([[np.nan]]), [.9], .7)

    def rows(self):
        gt = np.array([[29., 0, 0, 4, 2, 2, 0], [30., 0, 0, 4, 2, 2, 0],
                       [50., 0, 2., 4, 2, 2, 0], [70.4, 0, 0, 4, 2, 2, 0]])
        pred = gt[:3].copy()
        pred[:, 0] += 1
        pred[:, 2] += .5
        ious = np.zeros((3, 4))
        ious[0, 0] = .8
        ious[1, 1] = .8
        bev = ious.copy()
        bev[2, 2] = .8
        return detection_rows('000001', gt, [0, 1, 2, 0], pred, [.9, .8, .7], ious, bev,
                              [0, -40, -3, 70.4, 40, 1])

    def test_gt_population_boundaries_no_z_exclusion_and_bev(self):
        rows = self.rows()
        self.assertEqual(len(rows), 6)
        summary = detection_summary(rows)
        far = next(r for r in summary if r['mode'] == '3d_0.7' and r['population'] == 'all_car' and r['x_min'] == 50)
        self.assertEqual((far['gt'], far['missed']), (1, 1))
        self.assertIsNone(far['z_mae'])
        far_bev = next(r for r in summary if r['mode'] == 'bev_0.7' and r['population'] == 'all_car' and r['x_min'] == 50)
        self.assertEqual(far_bev['recall'], 1.)
        self.assertEqual(far_bev['z_mae'], .5)
        self.assertEqual(far_bev['xy_mae'], 1.)

    def test_paired_common_population_and_missed(self):
        a = self.rows()
        b = [dict(r) for r in a]
        b[0].update(matched=False, xy_error=None, z_error=None)
        paired = paired_detection(a, b)
        first = paired[0]
        self.assertEqual((first['left_only'], first['both']), (1, 0))
        self.assertIsNone(first['common_z_mae_delta'])
        with self.assertRaises(ValueError):
            paired_detection(a, b[:-1])

    def test_input_hash_includes_shapes_and_values(self):
        a = dict(x=np.array([[1., 2.]]), frame_id=np.array(['id']))
        self.assertEqual(array_hash(a), array_hash(dict(a)))
        self.assertNotEqual(array_hash(a), array_hash(dict(x=a['x'].reshape(2))))
        self.assertNotEqual(array_hash(a), array_hash(dict(x=a['x']+1)))


if __name__ == '__main__':
    unittest.main()
