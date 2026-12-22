"""Production data must match audited S0 geometry, including evaluation views."""

import copy
import json
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .evaluate_s0 import range_cleaner, range_evaluator
from .compare_s0_screening import compare, main as compare_main, training_sources
from .group_trace_s0 import Registry, install_group_trace
from .ray_expansion_s0 import ROOT
from .run_s0_group_check import expand_variants
from .run_s0_train_capacity import RNG
from .s0_dataset import install
from .test_s0_group_check import cpu_pipeline_factory, fixture_lookup, cpu_source
from .train_s0_screening import validate_effective_config, observation_epochs


class ScreeningTests(unittest.TestCase):
    def test_tail_observations_preserve_primary_and_validate_source_versions(self):
        self.assertEqual(observation_epochs(), [10, 20, 30, 40, 50, 60])
        self.assertEqual(observation_epochs(True), [10, 20, 30, 40]+list(range(50, 61)))
        path = '/project/train_s0_screening.py'
        old = {'source_sha256': {path: 'aace04e82aeddfd111086abd22fac55ea28613dada0e8d328e3f29b812d6e9bd'}}
        from .export_g1a import digest
        current = {'source_sha256': {path: digest(ROOT/'tools/experiments/v10/train_s0_screening.py')}}
        self.assertEqual(training_sources(old), training_sources(current))
        current['source_sha256'][path] = 'unreviewed-training-change'
        self.assertNotEqual(training_sources(old), training_sources(current))

    def test_finish_evaluation_reuses_saved_predictions_and_keeps_protocol(self):
        import pickle
        from types import SimpleNamespace
        from .finish_s0_evaluation import finish
        from .test_s0_group_check import attr
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root/'eval/epoch_60'
            output.mkdir(parents=True)
            protocol = dict(variant='A', train_frames=2, validation_frames=2,
                validation_info_sha256={}, effective_config={'DATA_CONFIG': {}, 'CLASS_NAMES': ['Car']},
                initial_model_sha256='initial')
            protocol_text = json.dumps(protocol)
            (root/'protocol.json').write_text(protocol_text)
            predictions = [{'frame_id': '000000'}, {'frame_id': '000001'}]
            (output/'predictions.pkl').write_bytes(pickle.dumps(predictions))
            for epoch in range(10, 60, 10):
                path = root/'eval'/('epoch_'+str(epoch))
                path.mkdir()
                (path/'metrics.json').write_text(json.dumps({'overall': {'ap': epoch}}))
            modules = {'torch': SimpleNamespace(load=lambda *a, **k: {'epoch': 60, 'it': 120}),
                'easydict': SimpleNamespace(EasyDict=attr),
                'pcdet.datasets.kitti.kitti_dataset_mm': SimpleNamespace(KittiDatasetMM=lambda *a, **k: object()),
                'pcdet.utils.common_utils': SimpleNamespace(create_logger=lambda: None)}
            result = dict(overall={'ap': 80}, evaluator_sha256='repaired')
            with patch.dict(sys.modules, modules), patch('tools.experiments.v10.evaluate_s0.metrics', return_value=(result, 'report')) as metric:
                finish(SimpleNamespace(run_dir=root, data_root=root))
                self.assertEqual(metric.call_args[0][1], predictions)
                self.assertTrue(metric.call_args[1]['detailed'])
            self.assertEqual((root/'protocol.json').read_text(), protocol_text)
            summary = json.loads((root/'summary.json').read_text())
            self.assertEqual(summary['status'], 'COMPLETE')
            self.assertEqual(summary['total_optimizer_steps'], 120)
            self.assertEqual(len(summary['overall_ap_curve']), 6)
            self.assertFalse(json.loads((output/'evaluation_repair.json').read_text())['training_and_inference_rerun'])

    def test_p6c_config_comparison_uses_post_construction_mlps(self):
        cfg = {'MODEL': {'MLPS': [[32, 32], [32, 32]]}, 'OPTIMIZATION': {'LR': .01}}
        expected = copy.deepcopy(cfg)
        # Execute the actual TEDMHead MLP mutation, without requiring GPU modules.
        source = (ROOT/'pcdet/models/roi_heads/ted_head.py').read_text(encoding='utf-8')
        mutation = next(line.strip() for line in source.splitlines()
                        if line.strip() == 'mlps[k] = [input_channels[src_name]] + mlps[k]')
        for k in range(2):
            exec(mutation, {'mlps': expected['MODEL']['MLPS'], 'k': k,
                        'input_channels': {'x_conv3': 64}, 'src_name': 'x_conv3'})
        with self.assertRaisesRegex(ValueError, 'MODEL.MLPS'):
            validate_effective_config(cfg, expected)
        cfg['MODEL']['MLPS'] = copy.deepcopy(expected['MODEL']['MLPS'])
        self.assertEqual(validate_effective_config(cfg, expected), expected)
        cfg['OPTIMIZATION']['LR'] = .005
        with self.assertRaisesRegex(ValueError, 'OPTIMIZATION.LR'):
            validate_effective_config(cfg, expected)

    def test_final_epoch_comparison_outputs_and_rejects_unequal_steps(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directories = []
            for value, variant in enumerate(('A', 'B', 'C', 'D')):
                directory = root/variant
                directory.mkdir()
                directories.append(directory)
                protocol = dict(variant=variant, seed=1024, batch_size=1,
                    gradient_accumulation_steps=1, epochs=60, lr=.01, train_frames=3712,
                    validation_frames=3769, frame_order='same', initial_model_sha256='same',
                    frozen_lookup_sha256='same', effective_config={}, training_info_sha256={},
                    validation_info_sha256={}, source_sha256={}, selection='epoch60', runtime={})
                ap = {'Car_3d/'+d+'_R40': 70.+value for d in ('easy', 'moderate', 'hard')}
                metrics = dict(overall=ap, evaluator_sha256='same-evaluator', range_ap={name: dict(ap=ap) for name in
                               ('0_20', '20_40', '40_60', '60plus', '40plus')}, localization={})
                summary = dict(status='COMPLETE', epochs=60, total_optimizer_steps=60*3712,
                    final_metrics=metrics, overall_ap_curve={str(e): ap for e in range(10, 61, 10)})
                (directory/'protocol.json').write_text(json.dumps(protocol))
                (directory/'summary.json').write_text(json.dumps(summary))
            result, _ = compare(directories)
            self.assertEqual(result['contrasts']['C-B']['range_ap']['40plus']['Car_3d/moderate_R40'], 1.)
            protocol['source_sha256'] = {'/project/evaluate_s0.py': 'repaired-evaluator'}
            (directories[-1]/'protocol.json').write_text(json.dumps(protocol))
            self.assertEqual(compare(directories)[0]['status'], 'COMPLETE_REVIEW_CONTRASTS')
            with patch.object(sys, 'argv', ['compare', '--runs']+[str(d) for d in directories]+['--output-dir', str(root/'comparison')]):
                compare_main()
            self.assertTrue((root/'comparison/ap_vs_epoch.png').stat().st_size > 1000)
            self.assertEqual(len((root/'comparison/ap_vs_epoch.csv').read_text().splitlines()), 25)
            summary['total_optimizer_steps'] -= 1
            (directories[-1]/'summary.json').write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                compare(directories)

    def test_audit_off_training_matches_audited_voxels_and_rng(self):
        for variant, name in [('B', 'fixed'), ('C', 'distance_R'), ('D', 'distance_r68')]:
            with tempfile.TemporaryDirectory() as temp:
                cfg, factory, package = cpu_pipeline_factory(Path(temp))
                rng = RNG()
                rng.seed(1024)
                reference, production = factory(), factory()
                production.voxel_size = production.data_processor.voxel_size
                production.point_cloud_range = np.asarray(cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
                lookup = fixture_lookup()
                registry = Registry(lookup['models'], lookup['fixed_radius_camera_z_m'], reference.get_calib)
                with patch.dict(sys.modules, {'pcdet.datasets.augmentor': package}):
                    records, captures, _ = install_group_trace(reference, registry, rng)
                    install(production, variant, lookup, rng)
                for index in (0, 1):
                    registry.clear()
                    records.clear()
                    captures.clear()
                    start = rng.capture()
                    original = reference[index]
                    expected = expand_variants(original, captures[-1], registry,
                        cfg.DATA_CONFIG.DATA_PROCESSOR[-1].VOXEL_SIZE, cfg.DATA_CONFIG.POINT_CLOUD_RANGE)[0][name]
                    end = rng.hashes()
                    rng.restore(start)
                    with patch('tools.experiments.v10.group_trace_s0.point_signatures', side_effect=AssertionError('audit called')):
                        actual = production[index]
                    self.assertEqual(end, rng.hashes())
                    for key, value in expected.items():
                        if isinstance(value, np.ndarray):
                            np.testing.assert_array_equal(actual[key], value)

    def test_evaluation_preserves_native_centers_in_all_three_views(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg, factory, package = cpu_pipeline_factory(Path(temp))
            utils = package.augmentor_utils
            trans_class = cpu_source(ROOT/'pcdet/datasets/augmentor/X_transform.py',
                dict(np=np, copy=copy, partial=partial, common_utils=utils.common_utils,
                     augmentor_utils=utils))['X_TRANS']
            reference, production = factory(), factory()
            for dataset in (reference, production):
                dataset.training, dataset.rot_num = False, 3
                dataset.x_trans = trans_class(cfg.DATA_CONFIG.X_TRANS, rot_num=3)
                dataset.point_feature_encoder.rot_num = 3
                dataset.data_processor = type(dataset.data_processor)(dataset.dataset_cfg.DATA_PROCESSOR,
                    np.asarray(cfg.DATA_CONFIG.POINT_CLOUD_RANGE), False, 3, 8)
                dataset.voxel_size = dataset.data_processor.voxel_size
                dataset.point_cloud_range = np.asarray(cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
            rng = RNG()
            rng.seed(1024)
            install(production, 'C', fixture_lookup(), rng)
            start = rng.capture()
            expected = reference[0]
            end = rng.hashes()
            rng.restore(start)
            actual = production[0]
            self.assertEqual(end, rng.hashes())
            np.testing.assert_array_equal(actual['transform_param'], expected['transform_param'])
            for view in ('', '1', '2'):
                for key in ('points', 'points_mm', 'voxels', 'voxel_coords', 'voxel_num_points'):
                    np.testing.assert_array_equal(actual[key+view], expected[key+view])
                count = len(expected['voxels_mm'+view])
                self.assertGreater(len(actual['voxels_mm'+view]), count)
                for key in ('voxels_mm', 'voxel_coords_mm', 'voxel_num_points_mm'):
                    np.testing.assert_array_equal(actual[key+view][:count], expected[key+view])
                self.assertLessEqual(len(actual['voxels_mm'+view]), 60000)

    def test_range_ignore_boundaries_and_native_difficulty(self):
        def native(gt, dt, cls, difficulty):
            return 3, [0, 0, 0, 1, -1], [0, 0, 0, -1], ['dontcare']
        gt = {'s0_lidar_range': np.array([39.99, 40., 60., 50., 50.])}
        dt = {'s0_lidar_range': np.array([39., 40., 60., 50.])}
        count, ignored_gt, ignored_dt, dc = range_cleaner(native, 40., 60.)(gt, dt, 0, 1)
        self.assertEqual(count, 1)
        self.assertEqual(ignored_gt, [1, 0, 1, 1, -1])
        self.assertEqual(ignored_dt, [1, 0, 1, -1])
        self.assertEqual(dc, ['dontcare'])

    def test_private_range_evaluator_keeps_official_module_unchanged(self):
        import io
        from types import ModuleType
        module = ModuleType('fixture_official')
        module.sysio = io
        source = (ROOT/'pcdet/datasets/kitti/kitti_object_eval_python/eval.py').read_text(encoding='utf-8')
        print_source = 'def print_str('+source.split('def print_str(', 1)[1].split('\ndef do_eval(', 1)[0]
        exec(print_source, vars(module))
        exec('def clean_data(g,d,c,f):\n return 1,[0],[0],[]\n'
             'def nested(g,d):\n return clean_data(g,d,0,1)\n'
             'def get_official_eval_result(g,d,c):\n result=nested(g,d)\n return result,print_str(result[0])\n', vars(module))
        ground, detection = {'s0_lidar_range': np.array([10.])}, {'s0_lidar_range': np.array([50.])}
        original = module.get_official_eval_result(ground, detection, ['Car'])
        result, report = range_evaluator(module, 40., 60.)(ground, detection, ['Car'])
        self.assertEqual(result[0], 0)
        self.assertEqual(report, '0\n')
        self.assertEqual(module.get_official_eval_result(ground, detection, ['Car']), original)


if __name__ == '__main__':
    unittest.main()
