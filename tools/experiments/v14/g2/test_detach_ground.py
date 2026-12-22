"""CPU checks: only the auxiliary Mean Feature gradient is detached."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

spec = importlib.util.spec_from_file_location(
    'detach_ground_test', str(Path(__file__).absolute().parents[3]/'pcdet/models/detectors/ground_head.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Detector(torch.nn.Module):
    def __init__(self, detached):
        super().__init__()
        self.backbone_3d = torch.nn.Module()
        for name in ('real_conv', 'vir_conv1', 'vir_conv2', 'vir_conv3'):
            setattr(self.backbone_3d, name, torch.nn.Linear(2, 2))
        self.ground_head = module.GroundHead(2, [.05]*3, [0, 0, -3, .8, .8, 1],
                                              pooling='mean_z_stats', detach_features=detached)
        with torch.no_grad():
            for param in self.parameters():
                param.fill_(.1)
            self.ground_head.predict[0].weight[:, 2:].zero_()

    def losses(self):
        feature = torch.ones(2, 2)
        for name in ('vir_conv1', 'vir_conv2', 'vir_conv3'):
            feature = getattr(self.backbone_3d, name)(feature)
        sparse = SimpleNamespace(spatial_shape=[20, 4, 4], features=feature,
                                 indices=torch.tensor([[0, 0, 1, 1], [0, 2, 1, 1]]))
        ground, metrics, _, _ = self.ground_head(sparse, torch.tensor([[0., .3, .3, -1., 50.]]), 1)
        detection = feature.square().mean()+self.backbone_3d.real_conv(torch.ones(2, 2)).square().mean()
        return ground, detection, metrics


class DetachTest(unittest.TestCase):
    def test_initialization_rng_and_checkpoint_shapes_unchanged(self):
        def make(**kwargs):
            return module.GroundHead(2, [.05]*3, [0, 0, -3, .8, .8, 1], 'mean_z_stats', **kwargs)
        torch.manual_seed(666)
        original = make()
        state = torch.get_rng_state()
        torch.manual_seed(666)
        detached = make(detach_features=True)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(set(original.state_dict()), set(detached.state_dict()))
        for key, value in original.state_dict().items():
            self.assertTrue(torch.equal(value, detached.state_dict()[key]), key)
        detached.load_state_dict(original.state_dict(), strict=True)
        original.load_state_dict(detached.state_dict(), strict=True)
        self.assertFalse(original.detach_features)

    def test_values_masks_and_head_gradients_identical(self):
        normal, detached = Detector(False), Detector(True)
        a, _, ma = normal.losses()
        b, _, mb = detached.losses()
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(ma, mb)
        ga = torch.autograd.grad(a, tuple(normal.ground_head.parameters()))
        gb = torch.autograd.grad(b, tuple(detached.ground_head.parameters()))
        for x, y in zip(ga, gb):
            self.assertTrue(torch.equal(x, y))

    def test_ground_connectivity_guard_in_both_modes(self):
        for detached in (False, True):
            model = Detector(detached)
            ground, _, _ = model.losses()
            metrics = module.check_ground_gradients(model, ground)
            self.assertGreater(metrics['ground/grad_head'], 0)
            self.assertEqual(metrics['ground/grad_connected_real'], 0)
            for group in ('vir_conv1', 'vir_conv2', 'vir_conv3'):
                if detached:
                    self.assertEqual(metrics['ground/grad_connected_'+group], 0)
                    self.assertEqual(metrics['ground/grad_'+group], 0)
                else:
                    self.assertGreater(metrics['ground/grad_'+group], 0)
            self.assertEqual(metrics['ground/detach_features'], int(detached))

    def test_detach_retains_detection_gradients_in_joint_training(self):
        model = Detector(True)
        ground, detection, _ = model.losses()
        parameters = list(model.parameters())
        g = torch.autograd.grad(ground, parameters, allow_unused=True, retain_graph=True)
        d = torch.autograd.grad(detection, parameters, allow_unused=True, retain_graph=True)
        joint = torch.autograd.grad(detection+.05*ground, parameters)
        for (name, _), gg, dd, total in zip(model.named_parameters(), g, d, joint):
            if name.startswith('backbone_3d.'):
                self.assertIsNone(gg)
                self.assertIsNotNone(dd)
                self.assertGreater(dd.abs().sum().item(), 0)
                torch.testing.assert_close(total, dd)
            else:
                self.assertIsNone(dd)
                self.assertIsNotNone(gg)
                torch.testing.assert_close(total, .05*gg)

    def test_connectivity_guard_rejects_wrong_detach_claim(self):
        normal = Detector(False)
        ground, _, _ = normal.losses()
        normal.ground_head.detach_features = True
        with self.assertRaises(RuntimeError):
            module.check_ground_gradients(normal, ground)
        detached = Detector(True)
        ground, _, _ = detached.losses()
        detached.ground_head.detach_features = False
        with self.assertRaises(RuntimeError):
            module.check_ground_gradients(detached, ground)


if __name__ == '__main__':
    unittest.main()
