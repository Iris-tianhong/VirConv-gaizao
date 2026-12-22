"""CPU checks for local permutations and cached-query evaluation."""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .shuffle_ground import (ErrorStore, VARIANTS, coverage, make_plan, permutation,
                             permute_bev, predict_queries, query_stencil, record_metrics,
                             repeat_summary)
from . import shuffle_ground

spec = importlib.util.spec_from_file_location(
    'shuffle_test_head', str(Path(__file__).absolute().parents[3]/'pcdet/models/detectors/ground_head.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ShuffleTest(unittest.TestCase):
    def test_driver_completes_and_cleans_own_scratch(self):
        class Backbone(torch.nn.Module):
            def forward(self, batch):
                batch['multi_scale_3d_features_mm'] = {'x_conv3': SimpleNamespace(
                    spatial_shape=[20, 4, 4], indices=torch.tensor([[0, 0, 1, 1], [0, 4, 1, 1], [0, 2, 2, 2]]),
                    features=torch.tensor([[1., 2.], [3., 4.], [5., 6.]]))}
                return batch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone_3d = Backbone()
                self.ground_head = module.GroundHead(2, [.05]*3, [0, 0, -3, .8, .8, 1], 'mean_z_stats')
                self.module_list = [self.backbone_3d]

            def _load_state_dict(self, state, strict):
                self.load_state_dict(state, strict=strict)

            def cuda(self):
                return self

        class Dataset:
            def __len__(self):
                return 2

            def __getitem__(self, index):
                return str(index)

            def collate_batch(self, samples):
                return dict(frame_id=np.array(samples), batch_size=1,
                            transform_param=np.array([[[0., 0., 1.]]], dtype=np.float32),
                            ground_points=np.array([[0., .3, .3, -1.5, 50.]], dtype=np.float32))

        def transfer(batch):
            for key in ('ground_points', 'transform_param'):
                batch[key] = torch.from_numpy(batch[key])

        cfg = SimpleNamespace(MODEL={'GROUND_POOLING': 'mean_z_stats'}, CLASS_NAMES=['Car'])
        model = Model()
        with tempfile.TemporaryDirectory() as directory:
            run, out = Path(directory), Path(directory)/'result'
            state = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save(dict(model_state=state, epoch=60), str(run/'last.pth'))
            argv = ['shuffle_ground', '--run', str(run), '--data-root', str(run), '--subset-dir', str(run),
                    '--out', str(out), '--batch-size', '1', '--repeats', '2']
            fake = SimpleNamespace(build_network=lambda *a: model, load_data_to_gpu=transfer)
            with patch.dict(sys.modules, {'pcdet.models': fake}), patch.object(sys, 'argv', argv), \
                    patch.object(shuffle_ground, 'load_config', return_value=cfg), \
                    patch.object(shuffle_ground, 'dataset_for', return_value=Dataset()):
                shuffle_ground.main()
            protocol = json.loads((out/'protocol.json').read_text())
            self.assertEqual(protocol['status'], 'complete')
            self.assertEqual(protocol['frames'], 2)
            self.assertEqual(protocol['epoch'], 60)
            self.assertEqual(len(json.loads((out/'inputs.json').read_text())), 2)
            self.assertEqual(len((out/'permutations.jsonl').read_text().splitlines()), 4)
            self.assertFalse(list(out.glob('residuals_*')))
            self.assertTrue((out/'metrics.csv').exists())
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, state[key]), key)
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def plan(self, active=None, scope='local', window=2.):
        if active is None:
            active = np.ones((6, 8), dtype=bool)
            active[1, 1] = False
        head = SimpleNamespace(x0=29., y0=-.6, dx=.2, dy=.2)
        return make_plan(active, head, np.array([0., 0., 1.]), window, scope)

    def test_permutation_stays_within_window_and_distance_group(self):
        plan = self.plan()
        source = permutation(plan, 666, '000001', 0)
        np.testing.assert_array_equal(np.sort(source), np.arange(len(source)))
        np.testing.assert_array_equal(plan['distance'][source], plan['distance'])
        np.testing.assert_array_equal(np.floor(plan['xy'][source]/2), np.floor(plan['xy']/2))
        np.testing.assert_array_equal(source, permutation(plan, 666, '000001', 0))
        self.assertFalse(np.array_equal(source, permutation(plan, 666, '000001', 1)))

    def test_full_vectors_z_pairs_empty_cells_and_batch_isolation(self):
        active = np.ones((6, 8), dtype=bool)
        active[1, 1] = False
        plans = [self.plan(active), self.plan(active)]
        sources = [permutation(p, 666, str(i), 0) for i, p in enumerate(plans)]
        bev = torch.zeros(2, 6, 8, 5)
        for bi, plan in enumerate(plans):
            value = torch.arange(len(plan['x'])).float()+1000*bi
            bev[bi, plan['y'], plan['x']] = torch.stack((value, value*10+1, value*100+2, value+.25, -value-.25), 1)
        original = bev.clone()
        for variant in VARIANTS:
            changed = permute_bev(bev, plans, sources, 3, variant)
            self.assertTrue(torch.equal(original, bev))
            self.assertEqual(changed[:, 1, 1].count_nonzero().item(), 0)
            for bi, plan in enumerate(plans):
                old = bev[bi, plan['y'], plan['x']]
                new = changed[bi, plan['y'], plan['x']]
                if variant != 'z_shuffle':
                    torch.testing.assert_close(new[:, :3], old[sources[bi], :3])
                else:
                    self.assertTrue(torch.equal(new[:, :3], old[:, :3]))
                if variant != 'feature_shuffle':
                    torch.testing.assert_close(new[:, 3:], old[sources[bi], 3:])
                else:
                    self.assertTrue(torch.equal(new[:, 3:], old[:, 3:]))
                if variant == 'joint_shuffle':
                    torch.testing.assert_close(new, old[sources[bi]])

    def test_inverse_transform_rotation_flip_scale(self):
        active = np.ones((3, 4), dtype=bool)
        head = SimpleNamespace(x0=2., y0=-3., dx=.2, dy=.2)
        angle, flip, scale = .3, 1., .98
        plan = make_plan(active, head, np.array([angle, flip, scale]), 2.)
        xy = plan['xy'] @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        xy[:, 1] *= -1
        xy *= scale
        np.testing.assert_allclose(xy[:, 0], head.x0+(plan['x']+.5)*head.dx)
        np.testing.assert_allclose(xy[:, 1], head.y0+(plan['y']+.5)*head.dy)

    def test_empty_and_singleton_support(self):
        for active in (np.zeros((3, 4), dtype=bool), np.eye(3, 4, dtype=bool)):
            plan = self.plan(active, window=.01)
            source = permutation(plan, 666, 'frame', 0)
            np.testing.assert_array_equal(source, np.arange(len(source)))
            values = np.zeros((len(source), 5))
            rows = coverage(plan, source, values, 3)
            self.assertEqual(sum(r['moved'] for r in rows), 0)
            json.dumps(rows, allow_nan=False)

    def test_distance_scope_preserves_bands(self):
        plan = self.plan(scope='distance')
        source = permutation(plan, 666, 'frame', 1)
        np.testing.assert_array_equal(plan['distance'], plan['distance'][source])
        self.assertEqual(len(plan['groups']), 2)

    def test_changed_coverage_distinguishes_identical_statistics(self):
        plan = self.plan()
        source = permutation(plan, 666, 'frame', 0)
        values = np.zeros((len(source), 5))
        values[:, 0] = np.arange(len(source))
        rows = coverage(plan, source, values, 3)
        self.assertGreater(sum(r['moved'] for r in rows), 0)
        self.assertEqual(sum(r['z_changed'] for r in rows), 0)
        self.assertEqual(sum(r['feature_changed'] for r in rows), sum(r['moved'] for r in rows))

    def test_mapping_is_frame_and_batch_order_invariant(self):
        plans = [self.plan(), self.plan()]
        a = permutation(plans[0], 666, 'frame_a', 3)
        b = permutation(plans[1], 666, 'frame_b', 3)
        for frame, expected in [('frame_b', b), ('frame_a', a)]:
            np.testing.assert_array_equal(permutation(self.plan(), 666, frame, 3), expected)

    def test_cached_query_matches_original_head_including_boundary(self):
        torch.manual_seed(666)
        head = module.GroundHead(2, [.05]*3, [0, 0, -3, 2.4, 2.4, 1], 'mean_z_stats').eval()
        head.export_samples = True
        sparse = SimpleNamespace(spatial_shape=[20, 12, 12],
                                 indices=torch.tensor([[0, 0, 1, 1], [0, 4, 1, 1], [0, 2, 2, 2], [0, 1, 5, 5]]),
                                 features=torch.randn(4, 2))
        labels = torch.tensor([[0., .05, .05, -1., 10.], [0., .3, .3, -1.5, 50.], [0., 2.35, 2.35, -1., 50.]])
        with torch.no_grad():
            head(sparse, labels, 1)
            before = {k: v.copy() for k, v in head.audit_samples.items()}
            bev, active = head.pool_bev(sparse, 1)
            stencil = query_stencil(head, torch.from_numpy(before['labels']), 12, 12)
            np.testing.assert_allclose(predict_queries(head, bev, stencil).numpy(), before['prediction'], atol=1e-7)
            plan = make_plan(active[0].numpy(), head, np.array([0, 0, 1]), 2.)
            source = permutation(plan, 666, 'frame', 0)
            for variant in VARIANTS:
                changed = permute_bev(bev, [plan], [source], 2, variant)
                prediction = predict_queries(head, changed, stencil)
                self.assertTrue(torch.isfinite(prediction).all())
                for k in ('labels', 'reachable', 'same'):
                    np.testing.assert_array_equal(head.audit_samples[k], before[k])

    def test_exact_spooled_p90_frame_delta_and_repeat_counts(self):
        import csv
        labels = np.array([[0, 0, 0, 0, 50], [0, 0, 0, 0, 50], [0, 0, 0, 0, 50]], dtype=np.float32)
        baseline = np.array([1., -2., 9.], dtype=np.float32)
        changed = np.array([2., -4., 20.], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            store = ErrorStore(Path(directory))
            output = io.StringIO()
            fields = ['frame','variant','repeat','x_min','count','mae','baseline_mae','mae_delta','bias','mean_abs_prediction_change']
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for name, prediction in [('full', baseline), ('z_shuffle', changed)]:
                record_metrics(store, writer, name, -1 if name == 'full' else 0, labels,
                               np.array([True, True, False]), prediction, baseline, np.array([2.]), ['frame'])
            rows = store.summarize()
            repeat_summary(rows)
            shuffled = next(r for r in rows if r['variant'] == 'z_shuffle')
            self.assertEqual(shuffled['count'], 2)
            self.assertEqual(shuffled['mae'], 1.5)
            self.assertEqual(shuffled['bias'], -.5)
            self.assertAlmostEqual(shuffled['p90'], 1.9)
            self.assertEqual(shuffled['mae_delta'], .75)
            self.assertEqual(shuffled['mean_abs_prediction_change'], .75)
            frames = list(csv.DictReader(io.StringIO(output.getvalue())))
            far = [r for r in frames if r['variant']=='z_shuffle' and r['x_min']=='50'][0]
            self.assertEqual(float(far['mae_delta']), .75)
            self.assertEqual(frames[0]['count'], '0')
            shuffled['count'] += 1
            with self.assertRaises(RuntimeError):
                repeat_summary(rows)


if __name__ == '__main__':
    unittest.main()
