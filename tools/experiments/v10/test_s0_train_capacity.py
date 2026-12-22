"""P6A tests: capacity edges and read-only observations of stateful pipelines.

Fake voxelization below is only a test fixture, never a server fallback.
"""

import csv
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .ray_expansion_s0 import voxel_mapping, numpy_voxelize_test_only
from .run_s0_train_capacity import (capacity_statistics, RNG, Observer, compare_frame,
                                    sampler_signature, write_results, parser, run)


SIZE = [1., 1., 1.]
LIMITS = [0., 0., 0., 20000., 2., 2.]


def points(n):
    value = np.zeros((n, 8), dtype=np.float32)
    value[:, 0] = np.arange(n)+.25
    value[:, 1:3] = .25
    value[:, 7] = 1
    return value


class MutableSampler:
    def __init__(self):
        self.sample_groups = {'Car': {'pointer': 0, 'indices': np.arange(10)}}
        self.sample_class_num = {'Car': '1'}

    def __call__(self, data_dict):
        state = self.sample_groups['Car']
        if state['pointer'] == 0:
            state['indices'] = np.random.permutation(10)
        data_dict['points'][:, 3] = state['indices'][state['pointer'] % 10]
        state['pointer'] += 1
        data_dict['points'][:, 4] = random.random()
        return data_dict


class FakeDataset:
    def __init__(self):
        self.data_augmentor = SimpleNamespace(data_augmentor_queue=[MutableSampler()])
        self.point_feature_encoder = SimpleNamespace(forward=self.encode)
        self.data_processor = SimpleNamespace(data_processor_queue=[self.shuffle_points, self.transform_points_to_voxels])

    def input_point_discard(self, value, rate):
        return value[np.random.permutation(len(value))[:5]]

    def encode(self, data):
        data['use_lead_xyz'] = True
        return data

    def shuffle_points(self, data_dict):
        for key in ('points', 'points_mm'):
            data_dict[key] = data_dict[key][np.random.permutation(len(data_dict[key]))]
        return data_dict

    def transform_points_to_voxels(self, data_dict):
        for suffix in ('', '_mm'):
            block = numpy_voxelize_test_only(data_dict['points'+suffix], SIZE, LIMITS)
            data_dict['voxels'+suffix] = block['voxels']
            data_dict['voxel_coords'+suffix] = block['coords']
            data_dict['voxel_num_points'+suffix] = block['num_points']
        return data_dict

    def __getitem__(self, index):
        data = {'points': points(10), 'frame_id': '{:06d}'.format(index), 'gt_boxes': np.ones((1, 8), np.float32)}
        for call in self.data_augmentor.data_augmentor_queue:
            data = call(data_dict=data)
        data['points_mm'] = self.input_point_discard(data['points'].copy(), rate=.8)
        data = self.point_feature_encoder.forward(data)
        for call in self.data_processor.data_processor_queue:
            data = call(data_dict=data)
        if index == 99:
            return self[1]  # native empty-GT style resampling fixture
        return data


class CapacityTests(unittest.TestCase):
    def calculate(self, n, keep=None):
        value = points(n)
        coords, inside = voxel_mapping(value, SIZE, LIMITS)
        return capacity_statistics(value, coords[:min(n, 16000) if keep is None else keep], SIZE, LIMITS)

    def test_exact_cap_is_not_truncation(self):
        row = self.calculate(16000)
        self.assertEqual(row['center_cap_hit'], 0)
        self.assertEqual(row['dropped_center_voxels'], 0)
        self.assertEqual(row['realizable_growth_16k'], 0.)
        self.assertEqual(row['realizable_growth_24k'], .5)

    def test_above_cap_and_native_count(self):
        row = self.calculate(16001)
        self.assertEqual(row['center_cap_hit'], 1)
        self.assertEqual(row['dropped_center_voxels'], 1)
        extra = self.calculate(16001, keep=15000)
        self.assertEqual(extra['kept_center_voxels'], 15000)
        self.assertEqual(extra['backend_count_differs_from_min'], 1)
        self.assertAlmostEqual(extra['realizable_growth_16k'], 1000./15000)

    def test_odd_rounding_full_budget(self):
        row = self.calculate(3)
        self.assertEqual(row['target_side_budget_beta05'], 1)
        self.assertEqual(row['budget_full_fulfillment_24k'], 1)
        self.assertNotEqual(row['realizable_growth_24k'], .5)

    def test_empty_growth_undefined(self):
        row = self.calculate(0)
        self.assertIsNone(row['realizable_growth_16k'])
        self.assertEqual(row['center_drop_ratio'], 0.)

    def test_range_retention_and_duplicate_points(self):
        value = points(4)
        value[:, 0] = [10.1, 20.1, 40.1, 60.1]
        value = np.concatenate([value, value])
        coords, inside = voxel_mapping(value, SIZE, LIMITS)
        row = capacity_statistics(value, coords[:2], SIZE, LIMITS)
        self.assertEqual(row['raw_center_voxels'], 4)
        self.assertEqual(row['in_range_source_points'], 8)
        self.assertEqual(row['raw_vox_60_plus'], 1)
        self.assertEqual(row['kept_vox_60_plus'], 0)
        self.assertEqual(row['source_points_60_plus'], 2)

    def test_invalid_native_coordinates_fail(self):
        with self.assertRaises(ValueError):
            capacity_statistics(points(1), np.array([[0, 0, 999]]), SIZE, LIMITS)
        with self.assertRaises(ValueError):
            capacity_statistics(points(1), np.array([[0, 0, 0], [0, 0, 0]]), SIZE, LIMITS)

    def test_rng_reads_do_not_consume(self):
        rng = RNG()
        rng.seed(1024)
        before = rng.hashes()
        rng.capture()
        rng.hashes()
        self.assertEqual(before, rng.hashes())

    def test_twin_sampler_progress_and_resampling(self):
        rng = RNG()
        rng.seed(1024)
        a = Observer(FakeDataset(), rng, SIZE, LIMITS, False)
        b = Observer(FakeDataset(), rng, SIZE, LIMITS, True)
        for index in (0, 1, 99, 2):
            row, check = compare_frame(a, b, index, rng)
            self.assertTrue(check['matched'])
            self.assertEqual(sampler_signature(a.augmentors), sampler_signature(b.augmentors))
            self.assertEqual(row['preprocessing_attempts'], 2 if index == 99 else 1)
            self.assertEqual(row['frame_id'], '000001' if index == 99 else '{:06d}'.format(index))
        self.assertEqual(a.augmentors[0].sample_groups['Car']['pointer'], 5)

    def test_compare_with_unhooked_original(self):
        # Independent control proves even the common read hooks leave behavior/RNG unchanged.
        rng = RNG()
        rng.seed(1024)
        plain = FakeDataset()
        traced = Observer(FakeDataset(), rng, SIZE, LIMITS, True)
        for index in (0, 1, 2):
            start = rng.capture()
            original = plain[index]
            end = rng.hashes()
            rng.restore(start)
            observed = traced.dataset[index]
            self.assertEqual(end, rng.hashes())
            for key in original:
                np.testing.assert_array_equal(original[key], observed[key])

    def test_rng_perturbation_is_detected(self):
        rng = RNG()
        rng.seed(1024)
        a = Observer(FakeDataset(), rng, SIZE, LIMITS, False)
        b = Observer(FakeDataset(), rng, SIZE, LIMITS, True)
        original = b.dataset.point_feature_encoder.forward
        def altered(data):
            np.random.random()
            return original(data)
        b.dataset.point_feature_encoder.forward = altered
        with self.assertRaises(AssertionError):
            compare_frame(a, b, 0, rng)

    def test_output_readback_and_growth_denominators(self):
        rows = []
        for i, n in enumerate((0, 3, 16001)):
            row = self.calculate(n)
            row.update(frame_id=str(i), view_id=0, requested_frame_id=str(i), preprocessing_attempts=1)
            rows.append(row)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            write_results(output, rows, {'stage': 'test_fixture'})
            summary = json.loads((output/'summary.json').read_text())
            self.assertEqual(summary['frame_views'], 3)
            self.assertEqual(summary['growth_rate_denominator_24k'], 2)
            self.assertEqual(summary['budget_full_fulfillment_rate_24k'], 1.)
            self.assertEqual(summary['growth_eq_05_rate_24k'], .5)
            with (output/'per_frame_view.csv').open(newline='') as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 3)
            with (output/'per_range.csv').open(newline='') as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 4)
            self.assertIn('arithmetic simulations', (output/'report.md').read_text())

    def test_runner_smoke_is_full_prefix_and_preserves_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frame_list = root/'train.txt'
            frame_list.write_text('000000\n000001\n')
            cfg_file = root/'config.yaml'
            cfg_file.write_text('test fixture only')
            processor = SimpleNamespace(VOXEL_SIZE=SIZE)
            dc = SimpleNamespace(DATA_PROCESSOR=[processor], POINT_CLOUD_RANGE=LIMITS,
                                 INFO_PATH={'train': []}, DATA_AUGMENTOR=SimpleNamespace(AUG_CONFIG_LIST=[]))
            cfg = SimpleNamespace(DATA_CONFIG=dc)
            def factory():
                dataset = FakeDataset()
                dataset.training, dataset.rot_num = True, 1
                dataset.sample_id_list = ['000000', '000001']
                dataset.kitti_infos = [{'point_cloud': {'lidar_idx': f}} for f in dataset.sample_id_list]
                dataset.data_processor.voxel_generator = SimpleNamespace(
                    spconv_ver='test_fixture', _voxel_generator=SimpleNamespace())
                return dataset
            for label, limit in [('smoke', 1), ('full', 0)]:
                args = parser().parse_args(['--data-root', str(root), '--frame-list', str(frame_list),
                                          '--cfg-file', str(cfg_file), '--output-dir', str(root/label),
                                          '--max-frames', str(limit)])
                with patch('tools.experiments.v10.run_s0_train_capacity.load_project', return_value=(cfg, factory, RNG())):
                    run(args)
            smoke = json.loads((root/'smoke/summary.json').read_text())
            full = json.loads((root/'full/summary.json').read_text())
            self.assertEqual(smoke['identity_passed_frame_views'], 1)
            self.assertEqual(full['identity_passed_frame_views'], 2)
            self.assertEqual(smoke['protocol']['requested_frames'], full['protocol']['requested_frames'][:1])
            self.assertEqual((root/'smoke/rng_stage_checks.jsonl').read_text(),
                             (root/'full/rng_stage_checks.jsonl').read_text().splitlines()[0]+'\n')
            self.assertEqual(cfg_file.read_text(), 'test fixture only')


if __name__ == '__main__':
    unittest.main()
