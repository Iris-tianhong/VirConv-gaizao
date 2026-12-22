"""CPU regressions for P6C data selection, accounting and paired-run checks."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .compare_s0_gpu_smoke import compare
from .group_trace_s0 import Registry, install_group_trace
from .run_s0_gpu_smoke import active_sites, select_expansion, summarize
from .run_s0_group_check import expand_variants
from .run_s0_train_capacity import RNG
from .test_s0_group_check import cpu_pipeline_factory, fixture_lookup


class GpuSmokeTests(unittest.TestCase):
    def test_selected_gpu_input_matches_validated_p6b_expansion(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg, factory, package = cpu_pipeline_factory(Path(temp))
            rng = RNG()
            rng.seed(1024)
            dataset = factory()
            lookup = fixture_lookup()
            registry = Registry(lookup['models'], lookup['fixed_radius_camera_z_m'], dataset.get_calib)
            with patch.dict(sys.modules, {'pcdet.datasets.augmentor': package}):
                _, captures, _ = install_group_trace(dataset, registry, rng)
            data = dataset[0]
            size, limits = cfg.DATA_CONFIG.DATA_PROCESSOR[-1].VOXEL_SIZE, cfg.DATA_CONFIG.POINT_CLOUD_RANGE
            expected = expand_variants(data, captures[-1], registry, size, limits)[0]
            for variant in ('fixed', 'distance_R', 'distance_r68'):
                actual = select_expansion(data, captures[-1], registry, variant, size, limits)
                batch = dataset.collate_batch([actual])
                self.assertEqual(batch['batch_size'], 1)
                self.assertEqual(len(batch['voxels_mm']), len(actual['voxels_mm']))
                self.assertTrue((batch['voxel_coords_mm'][:, 0] == 0).all())
                for key in ('voxels_mm', 'voxel_coords_mm', 'voxel_num_points_mm'):
                    np.testing.assert_array_equal(actual[key], expected[variant][key])
                for key in ('voxels', 'voxel_coords', 'voxel_num_points'):
                    np.testing.assert_array_equal(actual[key], data[key])

    def test_active_sites_count_both_branches_without_retaining_tensor(self):
        result = active_sites({'multi_scale_3d_features': {'x_conv1': SimpleNamespace(indices=np.zeros((12, 4)))},
                               'multi_scale_3d_features_mm': {'x_conv1': SimpleNamespace(indices=np.zeros((18, 4)))},
                               'other': np.zeros(2)})
        self.assertEqual(result, {'multi_scale_3d_features': {'x_conv1': 12},
                                  'multi_scale_3d_features_mm': {'x_conv1': 18}})

    def test_warmup_excluded_from_times_included_in_memory_and_finite_checks(self):
        rows = []
        for value in (100, 10, 20):
            row = {key: value for key in ('data_ms', 'h2d_ms', 'forward_ms', 'backward_ms',
                'optimizer_ms', 'iter_ms', 'observed_wall_ms', 'diagnostics_ms', 'input_voxels', 'input_voxels_mm')}
            row.update(loss_finite=True, grad_finite=True, peak_allocated_bytes=value,
                       peak_reserved_bytes=value*2, active_sites={'mm': {'x_conv1': value}})
            rows.append(row)
        result = summarize(rows, 1)
        self.assertEqual(result['iter_ms']['p50'], 15)
        self.assertEqual(result['active_sites']['mm']['x_conv1']['p50'], 15)
        self.assertEqual(result['peak_gpu_allocated_bytes'], 100)
        rows[0]['grad_finite'] = False
        self.assertFalse(summarize(rows, 1)['grad_finite'])

    def test_comparison_rejects_mismatched_centers_and_initial_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            directories = []
            for variant, count in (('A', 30), ('C', 30), ('B', 5), ('D', 5)):
                root = Path(temp)/variant
                root.mkdir()
                directories.append(root)
                protocol = dict(variant=variant, iterations=count, warmup=5 if count == 30 else 1,
                    seed=1024, batch_size=1, gradient_accumulation_steps=1,
                    scheduler_iterations_per_epoch=3712,
                    init='random', initial_model_sha256='same', checkpoint=None,
                    frozen_lookup_sha256='same', original_config={}, effective_config={}, runtime={}, source_sha256={})
                summary = dict(status='VARIANT_PASS', loss_finite=True, grad_finite=True, oom_or_cuda_errors=0)
                rows = [dict(iteration=i, requested_frames=[str(i)], actual_frames=[str(i)],
                             center_hashes=['same']) for i in range(count)]
                (root/'protocol.json').write_text(json.dumps(protocol))
                (root/'summary.json').write_text(json.dumps(summary))
                (root/'iterations.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            self.assertEqual(compare(directories[:2])['status'], 'AC_PASS')
            self.assertEqual(compare(directories)['status'], 'GO')
            target = directories[1]/'protocol.json'
            protocol = json.loads(target.read_text())
            protocol['batch_size'] = 2
            target.write_text(json.dumps(protocol))
            with self.assertRaisesRegex(ValueError, 'Batch=1'):
                compare(directories)
            protocol['batch_size'] = 1
            protocol['initial_model_sha256'] = 'different'
            target.write_text(json.dumps(protocol))
            with self.assertRaisesRegex(ValueError, 'initial_model'):
                compare(directories)
            protocol['initial_model_sha256'] = 'same'
            target.write_text(json.dumps(protocol))
            rows[0]['center_hashes'] = ['different']
            (directories[-1]/'iterations.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            with self.assertRaisesRegex(ValueError, 'center_hashes'):
                compare(directories)


if __name__ == '__main__':
    unittest.main()
