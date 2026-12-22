"""BS4 schedule, frame coverage and real Python augmentation/collation checks."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .run_s0_train_capacity import RNG
from .s0_dataset import install
from .test_s0_group_check import cpu_pipeline_factory, fixture_lookup
from .train_s0_screening import sampler_state, restore_samplers
from .train_s0_screening_bs4 import steps_per_epoch, batch_indices, learning_rate, training_batch


class BS4Tests(unittest.TestCase):
    def test_full_schedule_and_resume(self):
        n = steps_per_epoch(3712)
        self.assertEqual(n, 928)
        self.assertEqual(60*n, 55680)
        rates = np.array([learning_rate(s, n) for s in range(60*n)])
        self.assertAlmostEqual(rates[0], .0003)
        self.assertAlmostEqual(rates[3*n-1], .003)
        self.assertAlmostEqual(rates[3*n], .003)
        self.assertAlmostEqual(rates[-1], .00003)
        self.assertTrue((np.diff(rates[:3*n]) > 0).all())
        self.assertTrue((np.diff(rates[3*n:]) < 0).all())
        for epoch in (1, 3, 30, 59):
            np.testing.assert_array_equal([learning_rate(s, n) for s in range(epoch*n, epoch*n+5)],
                                          rates[epoch*n:epoch*n+5])

    def test_four_frame_groups_cover_every_frame_once(self):
        for epoch in (0, 30, 59):
            groups = batch_indices(3712, epoch)
            self.assertEqual(groups.shape, (928, 4))
            np.testing.assert_array_equal(groups.ravel(), np.random.RandomState(1024+epoch).permutation(3712))
            self.assertEqual(len(set(groups.ravel())), 3712)
        for count in (0, 2, 3711, 3714):
            with self.assertRaises(ValueError):
                steps_per_epoch(count)

    def test_b_four_frame_augmentation_and_native_collation(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg, factory, package = cpu_pipeline_factory(Path(temp))
            rng = RNG()
            rng.seed(1024)
            dataset = factory()
            dataset.sample_id_list = ['000000', '000001', '000002', '000003']
            dataset.voxel_size = dataset.data_processor.voxel_size
            dataset.point_cloud_range = np.asarray(cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
            with patch.dict(sys.modules, {'pcdet.datasets.augmentor': package}):
                install(dataset, 'B', fixture_lookup(), rng)
            samplers = [s for s in dataset.data_augmentor.data_augmentor_queue if hasattr(s, 'sample_groups')]
            saved_samplers = sampler_state(samplers)
            data_rng = rng.capture()
            samples = []
            snapshots = []
            for index in range(4):
                samples.append(dataset[index])
                snapshots.append(copy.deepcopy(samples[-1]))
            expected_data_rng = rng.hashes()
            for sample, snapshot in zip(samples, snapshots):
                for key in ('voxels_mm', 'voxel_coords_mm', 'gt_boxes'):
                    np.testing.assert_array_equal(sample[key], snapshot[key])
            expected = dataset.collate_batch(samples)
            restore_samplers(samplers, saved_samplers)
            rng.seed(99)
            model_rng = rng.hashes()
            actual, next_rng = training_batch(dataset, range(4), rng, data_rng)
            self.assertEqual(rng.hashes(), model_rng)
            self.assertEqual(rng.hashes(next_rng), expected_data_rng)
            self.assertEqual(actual['batch_size'], 4)
            self.assertEqual(actual['frame_id'].tolist(), dataset.sample_id_list)
            self.assertEqual(set(actual['voxel_coords_mm'][:, 0].tolist()), {0, 1, 2, 3})
            for key in ('voxels_mm', 'voxel_coords_mm', 'voxel_num_points_mm', 'gt_boxes'):
                np.testing.assert_array_equal(actual[key], expected[key])


if __name__ == '__main__':
    unittest.main()
