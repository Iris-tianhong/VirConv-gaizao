"""CPU checks for BS2 collation, schedule/resume and paired comparison."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .compare_s0_screening import compare
from .run_s0_train_capacity import RNG
from .s0_dataset import install
from .test_s0_group_check import cpu_pipeline_factory, fixture_lookup
from .train_s0_screening_bs2 import (RECIPE, OPTIMIZATION, batch_indices, learning_rate,
    restore_epoch_log, steps_per_epoch, training_batch)


class BS2Tests(unittest.TestCase):
    def test_schedule_endpoints_monotonicity_and_resume(self):
        count = steps_per_epoch(3712)
        self.assertEqual(count, 1856)
        self.assertEqual(60*count, 111360)
        rates = np.asarray([learning_rate(step, count) for step in range(60*count)])
        self.assertAlmostEqual(rates[0], .0003)
        self.assertAlmostEqual(rates[3*count-1], .003)
        self.assertAlmostEqual(rates[3*count], .003)
        self.assertAlmostEqual(rates[-1], .00003)
        self.assertTrue((np.diff(rates[:3*count]) > 0).all())
        self.assertTrue((np.diff(rates[3*count:]) < 0).all())
        # Epoch checkpoint stores completed steps. Its next step must not restart warmup.
        for completed in (1, 3, 30, 59):
            resumed = [learning_rate(s, count) for s in range(completed*count, completed*count+5)]
            np.testing.assert_array_equal(resumed, rates[completed*count:completed*count+5])
        for step in (-1, 60*count):
            with self.assertRaises(ValueError):
                learning_rate(step, count)

    def test_pairing_covers_every_frame_once_and_preserves_order(self):
        for epoch in (0, 1, 59):
            pairs = batch_indices(3712, epoch)
            self.assertEqual(pairs.shape, (1856, 2))
            self.assertEqual(len(set(pairs.flat)), 3712)
            np.testing.assert_array_equal(pairs.ravel(), np.random.RandomState(1024+epoch).permutation(3712))
        for count in (0, 1, 3711):
            with self.assertRaises(ValueError):
                steps_per_epoch(count)

    def test_native_two_frame_collation_and_registry_reset(self):
        # Actual Python augment/voxel/collate source, CPU geometry/extension fixtures.
        # Retaining sample 0 across sample 1 catches aliasing when Registry is cleared.
        for variant in ('A', 'B', 'C', 'D'):
            with tempfile.TemporaryDirectory() as temp:
                cfg, factory, package = cpu_pipeline_factory(Path(temp))
                rng = RNG()
                rng.seed(1024)
                dataset = factory()
                dataset.voxel_size = dataset.data_processor.voxel_size
                dataset.point_cloud_range = np.asarray(cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
                with patch.dict(sys.modules, {'pcdet.datasets.augmentor': package}):
                    install(dataset, variant, fixture_lookup(), rng)
                samplers = [s for s in dataset.data_augmentor.data_augmentor_queue if hasattr(s, 'sample_groups')]
                from .train_s0_screening import sampler_state, restore_samplers
                initial_samplers = sampler_state(samplers)
                data_rng = rng.capture()
                first = dataset[0]
                snapshot = copy.deepcopy(first)
                second = dataset[1]
                for key in ('voxels_mm', 'voxel_coords_mm', 'voxel_num_points_mm', 'gt_boxes'):
                    np.testing.assert_array_equal(first[key], snapshot[key])
                expected = dataset.collate_batch([first, second])
                expected_data_rng = rng.hashes()
                restore_samplers(samplers, initial_samplers)
                rng.seed(999)  # Model RNG must remain independent from augmentation RNG.
                before_model = rng.hashes()
                actual, next_data_rng = training_batch(dataset, (0, 1), rng, data_rng)
                self.assertEqual(rng.hashes(), before_model)
                self.assertEqual(rng.hashes(next_data_rng), expected_data_rng)
                self.assertEqual(actual['batch_size'], 2)
                self.assertEqual(actual['frame_id'].tolist(), ['000000', '000001'])
                for key in ('voxels_mm', 'voxel_coords_mm', 'voxel_num_points_mm', 'gt_boxes'):
                    np.testing.assert_array_equal(actual[key], expected[key])
                self.assertEqual(set(actual['voxel_coords_mm'][:, 0].tolist()), {0, 1})
                for i, sample in enumerate((first, second)):
                    selected = actual['voxel_coords_mm'][:, 0] == i
                    np.testing.assert_array_equal(actual['voxel_coords_mm'][selected, 1:], sample['voxel_coords_mm'])
                    np.testing.assert_array_equal(actual['voxels_mm'][selected], sample['voxels_mm'])

    def test_resume_repairs_interrupted_log_without_duplicate_epoch(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'epochs.jsonl'
            path.write_text('{"epoch":1}\n{"ep')
            checkpoint = dict(epoch=2, epoch_log=dict(epoch=2, lr_last=.0021))
            restore_epoch_log(path, checkpoint)
            restore_epoch_log(path, checkpoint)
            self.assertEqual([json.loads(line) for line in path.read_text().splitlines()],
                             [dict(epoch=1), checkpoint['epoch_log']])
            path.write_text('{"epoch":2}\n')
            with self.assertRaisesRegex(ValueError, 'missing or duplicate'):
                restore_epoch_log(path, checkpoint)

    def test_bs2_comparison_rejects_mixed_recipe_steps_and_optimizer(self):
        with tempfile.TemporaryDirectory() as temp:
            directories = [Path(temp)/v for v in 'ABCD']
            for value, directory in enumerate(directories):
                directory.mkdir()
                protocol = dict(variant=directory.name, recipe=RECIPE, seed=1024, batch_size=2,
                    gradient_accumulation_steps=1, epochs=60, lr=.003, train_frames=3712,
                    steps_per_epoch=1856, smoke_iters=0, optimization=OPTIMIZATION, db_info_sha256={},
                    evaluation_batch_size=1, observation_epochs=list(range(10, 61, 10)),
                    validation_frames=3769, frame_order='same', initial_model_sha256='same',
                    frozen_lookup_sha256='same', effective_config={}, training_info_sha256={},
                    validation_info_sha256={}, source_sha256={}, selection='epoch60', runtime={})
                ap = {'Car_3d/moderate_R40': 70.+value}
                metrics = dict(overall=ap, range_ap={'40plus': dict(ap=ap)}, evaluator_sha256='same')
                summary = dict(status='COMPLETE', epochs=60, total_optimizer_steps=111360,
                    final_metrics=metrics, overall_ap_curve={'60': ap})
                (directory/'protocol.json').write_text(json.dumps(protocol))
                (directory/'summary.json').write_text(json.dumps(summary))
            result, _ = compare(directories)
            self.assertEqual(result['contrasts']['C-B']['overall']['Car_3d/moderate_R40'], 1.)
            self.assertIn('BS2', result['note'])
            protocol_path = directories[-1]/'protocol.json'
            saved = copy.deepcopy(protocol)
            protocol['optimization'] = dict(OPTIMIZATION, LR=.01)
            protocol_path.write_text(json.dumps(protocol))
            with self.assertRaisesRegex(ValueError, 'optimization'):
                compare(directories)
            protocol_path.write_text(json.dumps(saved))
            summary['total_optimizer_steps'] = 222720  # BS1 step count cannot pass as BS2.
            (directories[-1]/'summary.json').write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                compare(directories)
            # A valid legacy BS1 run cannot be pooled with three valid BS2 runs.
            del saved['recipe']
            saved['batch_size'] = 1
            protocol_path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, 'cannot mix'):
                compare(directories)


if __name__ == '__main__':
    unittest.main()
