import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .geometry import MAX_SHIFT_M, OFFSETS_M, roi_queries, search_positions
from .run import MODES, corrected_boxes, train_data


class GeometryTest(unittest.TestCase):
    def test_ray_keeps_projection_and_control_matches_distances_and_heights(self):
        boxes = np.array([[30, 2, -1, 4, 2, 1.6, .2],
                          [50, -3, -.8, 4.1, 1.9, 1.5, -.4]], dtype=np.float32)
        q, _, _ = roi_queries(boxes, np.empty((0, 3), dtype=np.float32), np.ones(2, dtype=bool))
        camera = np.array([.1, -.07, -.2], dtype=np.float32)
        ray, ray_relation = search_positions(q, boxes, camera, 'ray')
        local, local_relation = search_positions(q, boxes, camera, 'local')
        np.testing.assert_array_equal(ray[:, :, 0], q)
        np.testing.assert_array_equal(local[:, :, 0], q)
        for positions in (ray, local):
            distance = np.linalg.norm(positions - q[:, :, None], axis=-1)
            np.testing.assert_allclose(distance, np.broadcast_to(OFFSETS_M, distance.shape), atol=1e-5)
        np.testing.assert_allclose(local[..., 2], ray[..., 2], atol=1e-6)
        rel = ray - camera
        normalized = rel[..., 1:] / rel[..., :1]
        np.testing.assert_allclose(normalized, np.broadcast_to(normalized[:, :, :1], normalized.shape), atol=1e-6)
        np.testing.assert_allclose(ray_relation[..., 1], 0, atol=1e-6)
        self.assertTrue((local_relation[..., 1] > .1).any())

    def test_only_valid_boxes_have_measured_support(self):
        boxes = np.array([[40, 0, 0, 4, 2, 2, 0], [40, 0, 0, 4, 2, 2, 0]], dtype=np.float32)
        xyz, _, distance = roi_queries(boxes, np.array([[39, -.5, -.5]], dtype=np.float32),
                                        np.array([True, False]))
        self.assertEqual(xyz.shape, (2, 8, 3))
        self.assertEqual(distance[0, 0], 0)
        self.assertTrue(np.isinf(distance[1]).all())

    def test_correction_only_moves_xy_and_zero_is_exact(self):
        boxes = np.arange(21, dtype=np.float32).reshape(3, 7)
        direction = np.array([[1, 0], [0, 1], [.6, .8]], dtype=np.float32)
        output = corrected_boxes(boxes, direction, np.array([0, -.5, .5], dtype=np.float32))
        np.testing.assert_array_equal(output[0], boxes[0])
        np.testing.assert_array_equal(output[:, 2:], boxes[:, 2:])
        np.testing.assert_allclose(output[:, :2] - boxes[:, :2], [[0, 0], [0, -.5], [.3, .4]], atol=1e-6)

    def test_train_selection_is_shared_even_if_one_arm_has_no_candidate(self):
        data = dict(positive=np.array([True, True, True, False]), target=np.arange(4),
                    supported=np.array([[True], [True], [False], [True]]),
                    lidar=np.zeros((4, 1, 1)), query_info=np.zeros((4, 1, 4)))
        for mode in MODES:
            data[mode + '_virtual'] = np.arange(4).reshape(4, 1, 1, 1)
            data[mode + '_relation'] = np.zeros((4, 1, 1, 2))
            data[mode + '_present'] = np.full((4, 1, 1), mode == 'ray', dtype=bool)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'train').mkdir()
            np.savez(str(root / 'train' / '000001.npz'), **data)
            selected = train_data(root, ['000001'])
        np.testing.assert_array_equal(selected['target'], [0, 1])
        np.testing.assert_array_equal(selected['local_virtual'], selected['ray_virtual'])
        self.assertFalse(selected['local_present'].any())


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch environment required')
class HeadTest(unittest.TestCase):
    def test_masks_and_sparse_voxel_interpolation(self):
        import torch
        from .model import sample_voxels

        sparse = SimpleNamespace(features=torch.tensor([[2.], [10.]]),
                                 indices=torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1]]),
                                 spatial_shape=[2, 2, 3])
        xyz = torch.tensor([[.5, .5, .5], [1., .5, .5], [2., .5, .5], [2.5, .5, .5], [-.1, .5, .5]])
        result, present = sample_voxels(sparse, xyz, [1, 1, 1], [0, 0, 0, 3, 2, 2], 1)
        np.testing.assert_allclose(result[:, 0].numpy(), [2, 6, 10, 0, 0])
        np.testing.assert_array_equal(present.numpy(), [True, True, True, False, False])
        sparse.features, sparse.indices = sparse.features[:0], sparse.indices[:0]
        result, present = sample_voxels(sparse, xyz, [1, 1, 1], [0, 0, 0, 3, 2, 2], 1)
        self.assertEqual(result.shape, (5, 1))
        self.assertFalse(present.any())

    def test_zero_initialization_backprop_and_exact_no_match(self):
        import torch
        from .model import RayResidualHead

        net = RayResidualHead(4, 6)
        args = (torch.randn(3, 2, 4), torch.zeros(3, 2, 4),
                torch.tensor([[True, True], [True, False], [False, False]]),
                torch.randn(3, 2, 4, 6), torch.zeros(3, 2, 4, 2),
                torch.tensor([True, False, True]).reshape(3, 1, 1).expand(3, 2, 4))
        start = net(*args)
        np.testing.assert_array_equal(start.detach().numpy(), [0, 0, 0])
        ((start - 0.5) ** 2).sum().backward()
        self.assertNotEqual(float(net.residual[-1].bias.grad), 0)
        with torch.no_grad():
            net.residual[-1].bias.fill_(20)
            shifted = net(*args).numpy()
        self.assertTrue(0 < shifted[0] <= MAX_SHIFT_M)
        np.testing.assert_array_equal(shifted[1:], [0, 0])

    def test_grid_zero_initialization_and_no_match_fallback(self):
        import torch
        from .model import GridRayResidualHead

        torch.manual_seed(11)
        net = GridRayResidualHead(4, 6)
        supported = torch.ones(3, 8, dtype=torch.bool)
        supported[2] = False
        present = torch.ones(3, 8, 5, dtype=torch.bool)
        present[1] = False
        args = (torch.randn(3, 8, 4), torch.zeros(3, 8, 4), supported,
                torch.randn(3, 8, 5, 6), torch.zeros(3, 8, 5, 2), present)
        initial = net(*args)
        self.assertTrue(torch.equal(initial, torch.zeros_like(initial)))
        ((initial - .2) ** 2).sum().backward()
        self.assertNotEqual(float(net.residual[-1].bias.grad), 0)
        with torch.no_grad():
            net.residual[-1].bias.fill_(20)
            shifted = net(*args)
        self.assertTrue(0 < float(shifted[0]) <= MAX_SHIFT_M)
        self.assertTrue(torch.equal(shifted[1:], torch.zeros_like(shifted[1:])))

    def test_grid_retains_spatial_correspondence_and_ignores_empty_candidates(self):
        import torch
        from .model import GridRayResidualHead

        net = GridRayResidualHead(1, 1, hidden=2)
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.zero_()
            net.value.weight[0, 0] = 1
            net.grid_fusion[0].weight[0, 2] = 1
            net.residual[0].weight[0, 0] = 1
            net.residual[-1].weight[0, 0] = 1
        lidar, info = torch.zeros(1, 8, 1), torch.zeros(1, 8, 4)
        supported = torch.ones(1, 8, dtype=torch.bool)
        virtual = torch.zeros(1, 8, 2, 1)
        virtual[0, 0, 0, 0] = 1
        relation = torch.zeros(1, 8, 2, 2)
        present = torch.zeros(1, 8, 2, dtype=torch.bool)
        present[:, :, 0] = True
        result = net(lidar, info, supported, virtual, relation, present)
        self.assertGreater(float(result), 0)
        swapped = virtual.clone()
        swapped[:, [0, 1]] = swapped[:, [1, 0]]
        changed = net(lidar, info, supported, swapped, relation, present)
        self.assertEqual(float(changed), 0)
        padded = virtual.clone()
        padded[:, :, 1] = 100
        self.assertTrue(torch.equal(result, net(lidar, info, supported, padded, relation, present)))
        with self.assertRaises(ValueError):
            net(lidar[:, :2], info[:, :2], supported[:, :2], virtual[:, :2], relation[:, :2], present[:, :2])

    def test_grid_head_learns_from_frozen_features(self):
        import torch
        from .model import GridRayResidualHead

        torch.manual_seed(13)
        lidar, info = torch.rand(8, 8, 4), torch.rand(8, 8, 4)
        supported = torch.ones(8, 8, dtype=torch.bool)
        virtual, relation = torch.rand(8, 8, 5, 6), torch.rand(8, 8, 5, 2)
        present = torch.ones(8, 8, 5, dtype=torch.bool)
        net = GridRayResidualHead(4, 6, hidden=8)
        optimizer = torch.optim.Adam(net.parameters(), lr=.01)
        target = torch.full((8,), .15)
        for _ in range(8):
            loss = (net(lidar, info, supported, virtual, relation, present) - target).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        final = (net(lidar, info, supported, virtual, relation, present) - target).pow(2).mean()
        self.assertLess(float(final), .15 ** 2)
        self.assertTrue(torch.isfinite(net.grid_fusion[0].weight.grad).all())


if __name__ == '__main__':
    unittest.main()
