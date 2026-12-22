"""P6B tests and small native directed cases for missing operator coverage."""

import ast
import copy
import json
import math
import pathlib
import pickle
import random
import tempfile
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch

import numpy as np

from .group_trace_s0 import (Registry, VARIANTS, COVERAGE, ids, clean, pyramid_map,
                             private_function, install_group_trace)
from .ray_expansion_s0 import ROOT, load_calibration_class, numpy_voxelize_test_only
from .run_s0_train_capacity import RNG, array_signature
from .run_s0_group_check import expand_variants, actual_position_ranges, aggregate, check_batch, run, parser


def fixture_calib():
    return load_calibration_class()({'P2': np.array([[700., 0, 600, -140], [0, 710., 170, 71], [0, 0, 1., 0]], np.float32),
        'R0': np.eye(3, dtype=np.float32),
        'Tr_velo2cam': np.array([[0, -1., 0, .3], [0, 0, -1., -.2], [1., 0, 0, .1]], np.float32)})


def fixture_lookup():
    model = dict(kind='constant', constant_m=.8, floor_m=.01)
    return {'models': {'distance_R': model, 'distance_r68': dict(model)}, 'fixed_radius_camera_z_m': .89}


def dense_fixture():
    boxes = np.array([[20., 0., 0., 6., 6., 4., 0.], [40., 0., 0., 6., 6., 4., 0.]], np.float32)
    lattice = np.stack(np.meshgrid(np.linspace(-2.8, 2.8, 9), np.linspace(-2.8, 2.8, 9),
                                  np.linspace(-1.8, 1.8, 7)), axis=-1).reshape(-1, 3)
    xyz = np.concatenate([lattice+box[:3] for box in boxes]).astype(np.float32)
    features = np.ones((len(xyz), 5), np.float32)
    features[:, 0] = np.linspace(.05, .9, len(xyz))
    features[:, 1:4] = [40., 80., 120.]
    points = np.column_stack([xyz, features])
    return {'points': points, 'gt_boxes': boxes, 'gt_names': np.array(['Car', 'Car']),
            'valid_noise': np.ones(2, bool)}


def assert_clean_arrays(original, traced):
    observed = clean(traced)
    for key, value in original.items():
        if isinstance(value, np.ndarray):
            if array_signature(value) != array_signature(observed[key]):
                raise AssertionError('directed native output differs: '+key)


def directed_native_checks(factory, lookup, rng, coverage):
    """Only missing operators: real project callables on isolated fixed inputs.

    These cases are separate from the 128 measured frames. Probabilities are
    forced only in copied fixture configs; native measured config is untouched.
    """
    missing = [k for k in COVERAGE if not coverage[k]]
    if not missing:
        return {}
    reference, traced = factory(), factory()
    registry = Registry(lookup['models'], lookup['fixed_radius_camera_z_m'], traced.get_calib)
    _, _, traced_originals = install_group_trace(traced, registry, rng)
    native_ops = reference.data_augmentor.data_augmentor_queue
    traced_ops = traced.data_augmentor.data_augmentor_queue
    mapping = {'gt_sampling_trigger_count': 0, 'da_sampling_trigger_count': 1,
               'local_noise_affected_groups': 2, 'world_rotation_count': 3,
               'world_flip_count': 4, 'world_scaling_count': 5,
               'local_trans_affected_groups': 6, 'pyramid_drop_trigger_count': 7,
               'pyramid_sparsify_trigger_count': 7, 'pyramid_swap_trigger_count': 7}
    output = {}
    frame = reference.sample_id_list[0]
    for key in missing:
        index = mapping[key]
        registry.clear()
        before = dense_fixture()
        before['calib'] = reference.get_calib(frame)
        forced = {}
        if index == 7:
            forced = {'DROP_PROB': float(key == 'pyramid_drop_trigger_count'),
                      'SPARSIFY_PROB': float(key == 'pyramid_sparsify_trigger_count'),
                      'SWAP_PROB': float(key == 'pyramid_swap_trigger_count'),
                      'SPARSIFY_MAX_NUM': 2, 'SWAP_MAX_NUM': 2}
            for op in (native_ops[index], traced_originals[index]):
                op.keywords['config'].update(forced)
        observed_input = copy.deepcopy(before)
        observed_input['points'] = registry.register(observed_input['points'], traced.get_calib(frame))
        if index < 2:
            native_sampler = native_ops[index]
            traced_sampler = traced_originals[index]
            info = None
            for entry in native_sampler.db_infos['Car']:
                local = np.fromfile(str(native_sampler.root_path/entry['path']), np.float32).reshape(-1, 8)
                if np.count_nonzero(local[:, 7] == 1) >= 5:
                    info = entry
                    break
            if info is None:
                output[key] = {'passed': False, 'reason': 'no source database object with VP'}
                continue
            boxes = np.asarray([info['box3d_lidar']], dtype=np.float32).copy()
            if index == 1:
                boxes[:, 0] += 5.  # directed DA placement, not measured sampling config
            before['road_plane'] = observed_input['road_plane'] = np.array([0., -1., 0., 1.65], np.float32)
            native = partial(native_sampler.add_sampled_boxes_to_scene, sampled_gt_boxes=boxes.copy(), total_valid_sampled_dict=[info])
            observed = partial(traced_sampler.add_sampled_boxes_to_scene, sampled_gt_boxes=boxes.copy(), total_valid_sampled_dict=[info])
        else:
            native, observed = native_ops[index], traced_ops[index]
        # Seed zero makes the native x flip active; all inputs/configs are fixed.
        rng.seed(0)
        start = rng.capture()
        expected = native(data_dict=copy.deepcopy(before))
        end = rng.hashes()
        rng.restore(start)
        actual = observed(data_dict=observed_input)
        if end != rng.hashes():
            raise AssertionError('directed operator changed RNG: '+key)
        assert_clean_arrays(expected, actual)
        for variant in VARIANTS:
            registry.groups(actual['points'][:, :8], ids(actual['points']), variant)
        triggered = registry.coverage[key]
        output[key] = dict(passed=triggered > 0, actual_trigger_count=triggered,
                           native_center_and_rng_identity=True, forced_fixture_parameters=forced,
                           seed=0, group_consistency_violations=0,
                           source_db_checks=dict(registry.db))
    return output


def cpu_pyramid_functions():
    """Execute real CPU pyramid source with fixture geometry; no torch fallback.

    This is only for local unit tests. directed_native_checks imports/runs the
    actual project geometry and compiled operators on the server.
    """
    from scipy.spatial import Delaunay
    def corners(boxes):
        template = np.array([[1, 1, -1], [1, -1, -1], [-1, -1, -1], [-1, 1, -1],
                             [1, 1, 1], [1, -1, 1], [-1, -1, 1], [-1, 1, 1]], np.float32)/2
        return boxes[:, None, :3]+template[None]*boxes[:, None, 3:6]
    path = ROOT/'pcdet/datasets/augmentor/augmentor_utils.py'
    module = ast.parse(path.read_text(encoding='utf-8'))
    names = ('get_pyramids', 'one_hot', 'points_in_pyramids_mask', 'local_pyramid_dropout',
             'local_pyramid_sparsify', 'local_pyramid_swap')
    module.body = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {'np': np, '__name__': __name__, 'box_utils': SimpleNamespace(
                 boxes_to_corners_3d=corners, in_hull=lambda xyz, hull: Delaunay(hull).find_simplex(xyz) >= 0)}
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


class AttrDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)


def attr(value):
    if isinstance(value, dict):
        return AttrDict({key: attr(v) for key, v in value.items()})
    if isinstance(value, list):
        return [attr(v) for v in value]
    return value


def cpu_source(path, namespace):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []  # local fixtures use Python implementations of native jit source
    namespace = dict(namespace, __name__=__name__)
    exec(compile(ast.fix_missing_locations(tree), str(path), 'exec'), namespace)
    return namespace


def cpu_pipeline_factory(root):
    """Original Python training source with test-only CPU extension fixtures.

    Exercises private-copy plumbing/RNG, not a substitute for server spconv and
    compiled geometry. Native directed cases above never use this factory.
    """
    import yaml
    from collections import defaultdict
    pyramid = cpu_pyramid_functions()
    box = pyramid.get_pyramids.__globals__['box_utils']
    def rotate(points, angles):
        values = points.copy()
        for i, angle in enumerate(angles):
            c, s = np.float32(np.cos(angle)), np.float32(np.sin(angle))
            matrix = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], np.float32)
            values[i, :, :3] = np.dot(points[i, :, :3], matrix)
        return values
    def inside(points, boxes):
        flags = np.zeros((len(points), len(boxes)), bool)
        for i, b in enumerate(boxes):
            flags[:, i] = (np.abs(points[:, :3]-b[:3]) <= b[3:6]/2).all(1)
        return flags
    def enlarge(boxes, extra_width):
        value = boxes.copy()
        value[:, 3:6] += np.asarray(extra_width)*2
        return value
    common = SimpleNamespace(rotate_points_along_z=rotate,
        limit_period=lambda x, offset, period: x-np.floor(x/period+offset)*period,
        keep_arrays_by_name=lambda names, classes: np.array([i for i, n in enumerate(names) if n in classes], dtype=np.int64),
        mask_points_by_range=lambda points, limit_range: ((points[:, :2] >= np.array(limit_range[:2])) &
                                                         (points[:, :2] <= np.array(limit_range[3:5]))).all(1))
    box.enlarge_box3d = enlarge
    box.remove_points_in_boxes3d = lambda points, boxes: points[~inside(points, boxes).any(1)]
    box.mask_boxes_outside_range_numpy = lambda boxes, limits, min_num_corners=1: ((boxes[:, :3] >= np.array(limits[:3])) & (boxes[:, :3] < np.array(limits[3:]))).all(1)
    np_ops = cpu_source(ROOT/'pcdet/utils/box_np_ops.py', {'np': np, 'math': math})
    utils = cpu_source(ROOT/'pcdet/datasets/augmentor/augmentor_utils.py',
                       {'np': np, 'math': math, 'copy': copy, 'box_utils': box,
                        'common_utils': common, 'box_np_ops': SimpleNamespace(**np_ops)})
    sampler = cpu_source(ROOT/'pcdet/datasets/augmentor/database_sampler.py',
                         {'np': np, 'copy': copy, 'random': random, 'pickle': pickle, 'pathlib': pathlib,
                          'box_utils': box, 'iou3d_nms_utils': SimpleNamespace(
                            boxes_bev_iou_cpu=lambda a, b: np.zeros((len(a), len(b)), np.float32))})
    aug = cpu_source(ROOT/'pcdet/datasets/augmentor/data_augmentor.py',
                     {'np': np, 'partial': partial, 'common_utils': common,
                      'augmentor_utils': SimpleNamespace(**utils), 'database_sampler': SimpleNamespace(**sampler)})
    encoder = cpu_source(ROOT/'pcdet/datasets/processor/point_feature_encoder.py', {'np': np})
    class FixtureGenerator:
        def __init__(self, vsize_xyz, coors_range_xyz, num_point_features, max_num_points_per_voxel, max_num_voxels):
            self.size, self.limits, self.max_points, self.cap = vsize_xyz, coors_range_xyz, max_num_points_per_voxel, max_num_voxels
        def generate(self, points):
            if not points.flags.c_contiguous:
                raise ValueError('voxel input must be C-contiguous')
            block = numpy_voxelize_test_only(points, self.size, self.limits, self.max_points, self.cap)
            return block['voxels'], block['coords'], block['num_points']
    proc = cpu_source(ROOT/'pcdet/datasets/processor/data_processor.py',
                      {'np': np, 'partial': partial, 'box_utils': box, 'common_utils': common})
    proc['DataProcessor'].__init__.__globals__['VoxelGeneratorWrapper'] = FixtureGenerator
    template = cpu_source(ROOT/'pcdet/datasets/dataset.py',
                          {'np': np, 'copy': copy, 'torch_data': SimpleNamespace(Dataset=object),
                           'common_utils': common, 'defaultdict': defaultdict})['DatasetTemplate']
    config = yaml.safe_load((ROOT/'tools/cfgs/models/kitti/VirConv-T.yaml').read_text())
    base = yaml.safe_load((ROOT/'tools/cfgs/dataset_configs/kitti_dataset.yaml').read_text())
    base.update(config['DATA_CONFIG'])
    config['DATA_CONFIG'] = base
    cfg = attr(config)
    obj = dense_fixture()['points'][:40].copy()
    obj[:, :3] -= np.array([20., 0., 0.])
    (root/'object.bin').write_bytes(obj.tobytes())
    entry = dict(path='object.bin', image_idx='000123', name='Car',
                 box3d_lidar=np.array([35., 0., 0., 6., 6., 4., 0.], np.float32),
                 difficulty=0, num_points_in_gt=len(obj))
    with (root/'kitti_dbinfos_train_mm.pkl').open('wb') as handle:
        pickle.dump({'Car': [copy.deepcopy(entry) for _ in range(10)]}, handle)
    (root/'kitti_infos_train.pkl').write_bytes(pickle.dumps(['test fixture infos']))
    class FixtureDataset:
        prepare_data = template.prepare_data
        partition = template.partition
        input_point_discard = template.input_point_discard
        collate_batch = template.collate_batch
        def __init__(self):
            self.training, self.rot_num = True, 1
            self.dataset_cfg = copy.deepcopy(cfg.DATA_CONFIG)
            self.class_names, self.x_trans = ['Car'], None
            self.input_discard_rate = .8
            self.sample_id_list = ['000000', '000001']
            self.kitti_infos = [{'point_cloud': {'lidar_idx': frame}} for frame in self.sample_id_list]
            self.data_augmentor = aug['DataAugmentor'](root, self.dataset_cfg.DATA_AUGMENTOR, self.class_names)
            self.point_feature_encoder = encoder['PointFeatureEncoder'](self.dataset_cfg.POINT_FEATURE_ENCODING)
            self.data_processor = proc['DataProcessor'](self.dataset_cfg.DATA_PROCESSOR,
                np.asarray(self.dataset_cfg.POINT_CLOUD_RANGE), True, 1, 8)
        def get_calib(self, frame):
            calibration = fixture_calib()
            calibration.P2[0, 3] -= int(frame)*.01
            # Rebuild derived tx/ty after changing P2, like a real calibration load.
            return type(calibration)({'P2': calibration.P2, 'R0': calibration.R0, 'Tr_velo2cam': calibration.V2C})
        def __len__(self):
            return 2
        def __getitem__(self, index):
            data = dense_fixture()
            data.update(frame_id=self.sample_id_list[index], calib=self.get_calib(self.sample_id_list[index]),
                        road_plane=np.array([0., -1., 0., 1.65]), mm=np.ones((1, 1)))
            return self.prepare_data(data)
    package = ModuleType('pcdet.datasets.augmentor')
    package.augmentor_utils = SimpleNamespace(**utils)
    return cfg, FixtureDataset, package


class GroupTests(unittest.TestCase):
    def test_clean_points_are_contiguous_without_changing_values(self):
        tagged = np.arange(54, dtype=np.float32).reshape(6, 9)
        metadata = np.array([1, 2])
        for points in (tagged, tagged[::-1], tagged[:0]):
            result = clean({'points': points, 'points_mm': points, 'metadata': metadata})
            for key in ('points', 'points_mm'):
                self.assertTrue(result[key].flags.c_contiguous)
                self.assertEqual(result[key].dtype, points.dtype)
                np.testing.assert_array_equal(result[key], points[:, :8])
            self.assertIs(result['metadata'], metadata)

    def registry(self):
        lookup = fixture_lookup()
        return Registry(lookup['models'], lookup['fixed_radius_camera_z_m'], lambda frame: fixture_calib())

    def test_ids_and_columns_never_become_features(self):
        registry = self.registry()
        points = dense_fixture()['points'][:5]
        tagged = registry.register(points, fixture_calib())
        np.testing.assert_array_equal(tagged[:, :8], points)
        np.testing.assert_array_equal(ids(tagged), np.arange(5))
        tagged[0, 8] = .5
        with self.assertRaises(AssertionError):
            ids(tagged)

    def test_shared_object_shifts_and_source_calibration(self):
        calls = []
        registry = self.registry()
        registry.get_calib = lambda frame: calls.append(frame) or fixture_calib()
        local = dense_fixture()['points'][:5].copy()
        local[:, :3] -= [20., 0., 0.]
        tagged = registry.register_db(local, {'image_idx': '000123', 'path': 'object.bin', 'box3d_lidar': np.array([20., 0, 0, 6, 6, 4, 0])})
        tagged[:, :3] += [35., 1., -.5]
        registry.operate(tagged, [35., 1., -.5], [0, 1, 2])
        for variant in VARIANTS:
            registry.groups(tagged[:, :8], ids(tagged), variant)
        self.assertEqual(calls, ['000123'])
        self.assertEqual(registry.db['num_db_target_calib_misuse'], 0)
        self.assertEqual(registry.db['num_db_source_calib_loaded'], 1)
        with self.assertRaises(ValueError):
            registry.register_db(local, {'path': 'missing.bin', 'box3d_lidar': np.zeros(7)})

    def test_pyramid_drop_and_sparsify_preserve_groups_rng_and_features(self):
        utils = cpu_pyramid_functions()
        for name, extra in [('local_pyramid_dropout', (1.,)), ('local_pyramid_sparsify', (1., 2))]:
            registry = self.registry()
            fixture = dense_fixture()
            tagged = registry.register(fixture['points'], fixture_calib())
            rng = RNG()
            rng.seed(0)
            start = rng.capture()
            native = getattr(utils, name)(fixture['gt_boxes'].copy(), fixture['points'].copy(), *extra)
            end = rng.hashes()
            rng.restore(start)
            traced = private_function(getattr(utils, name), registry)(fixture['gt_boxes'].copy(), tagged, *extra)
            self.assertEqual(end, rng.hashes())
            np.testing.assert_array_equal(native[1], traced[1][:, :8])
            self.assertTrue(len(traced[1]) < len(tagged))
            registry.groups(traced[1][:, :8], ids(traced[1]), 'zero_radius')

    def test_pyramid_swap_uses_exact_native_features_and_branch_lineage(self):
        utils = cpu_pyramid_functions()
        registry = self.registry()
        fixture = dense_fixture()
        tagged = registry.register(fixture['points'], fixture_calib())
        original_n = registry.n
        rng = RNG()
        rng.seed(0)
        start = rng.capture()
        native = utils.local_pyramid_swap(fixture['gt_boxes'].copy(), fixture['points'].copy(), 1., 2)
        end = rng.hashes()
        rng.restore(start)
        traced = private_function(utils.local_pyramid_swap, registry)(fixture['gt_boxes'].copy(), tagged, 1., 2)
        self.assertEqual(end, rng.hashes())
        np.testing.assert_array_equal(native[1], traced[1][:, :8])
        self.assertGreater(registry.coverage['pyramid_swap_trigger_count'], 0)
        self.assertGreater(registry.n, original_n)
        self.assertTrue((registry.lineage[ids(traced[1])] < original_n).all())
        for variant in VARIANTS:
            registry.groups(traced[1][:, :8], ids(traced[1]), variant)

    def test_variants_zero_beta_center_prefix_and_range_accounting(self):
        registry = self.registry()
        points = dense_fixture()['points'][::17]
        tagged = registry.register(points, fixture_calib())
        size, limits = [.2, .2, .2], [0, -10, -5, 80, 10, 5]
        block = numpy_voxelize_test_only(points, size, limits, max_voxels=16000)
        data = {'voxels_mm': block['voxels'], 'voxel_coords_mm': block['coords'], 'voxel_num_points_mm': block['num_points']}
        outputs, rows, source, position, identity, _ = expand_variants(data,
            dict(points=points, tags=ids(tagged), frame_id='000001'), registry, size, limits)
        self.assertTrue(all(identity.values()))
        self.assertEqual(len(rows), 3)
        for variant in VARIANTS[:3]:
            selected = [r for r in rows if r['model'] == variant][0]
            self.assertGreater(selected['num_hardware_kept_side_voxels'], 0)
            self.assertFalse(selected['side_hardware_limited'])
            self.assertEqual(sum(r['hardware_kept'] for r in source if r['model'] == variant),
                             selected['num_hardware_kept_side_voxels'])
            self.assertEqual(sum(r['hardware_kept'] for r in position if r['model'] == variant),
                             selected['num_hardware_kept_side_voxels'])

    def test_source_distance_survives_placement(self):
        registry = self.registry()
        points = dense_fixture()['points'][:3].copy()
        points[:, 0] = 65.
        tagged = registry.register(points, fixture_calib())
        tagged[:, 0] -= 50.
        registry.operate(tagged, [50.], [0], -1)
        group = registry.groups(tagged[:, :8], ids(tagged), 'distance_R')
        self.assertTrue((group['source_distance_bin'] == 3).all())
        self.assertTrue((np.linalg.norm(group['points'][:, 0, :3], axis=1) < 20).all())

    def test_wrong_group_transform_fails(self):
        registry = self.registry()
        tagged = registry.register(dense_fixture()['points'][:3], fixture_calib())
        registry.xyz[0, 0, 0, 0] += 1.
        with self.assertRaises(AssertionError):
            registry.groups(tagged[:, :8], ids(tagged), 'fixed')

    def test_full_python_training_chain_matches_native_and_rng(self):
        from .group_trace_s0 import install_reference_records
        from .run_s0_train_capacity import assert_output_identity, sampler_signature
        with tempfile.TemporaryDirectory() as temp:
            cfg, factory, package = cpu_pipeline_factory(Path(temp))
            rng = RNG()
            rng.seed(1024)
            reference, traced = factory(), factory()
            lookup = fixture_lookup()
            registry = Registry(lookup['models'], lookup['fixed_radius_camera_z_m'], traced.get_calib)
            native_records, native_samplers = install_reference_records(reference, rng)
            with patch.dict(sys.modules, {'pcdet.datasets.augmentor': package}):
                records, captures, samplers = install_group_trace(traced, registry, rng)
            for index in (0, 1):
                native_records.clear()
                records.clear()
                captures.clear()
                registry.clear()
                start = rng.capture()
                original = reference[index]
                end = rng.hashes()
                rng.restore(start)
                observed = traced[index]
                self.assertEqual(end, rng.hashes())
                self.assertEqual(native_records, records)
                self.assertEqual(sampler_signature(native_samplers), sampler_signature(samplers))
                assert_output_identity(original, observed)
                outputs, rows, _, _, checks, _ = expand_variants(observed, captures[-1], registry,
                    cfg.DATA_CONFIG.DATA_PROCESSOR[-1].VOXEL_SIZE, cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
                self.assertTrue(all(checks.values()))
                self.assertGreater(registry.db['num_db_groups_expanded'], 0)
                self.assertEqual(len(rows), 3)
                check_batch(traced, [original, original], [outputs, outputs])

    def test_runner_output_and_native_directed_coverage_readback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, factory, package = cpu_pipeline_factory(root)
            frames = root/'train.txt'
            frames.write_text('000000\n000001\n')
            lookup = fixture_lookup()
            lookup['fixed_radius_camera_z_m'] = .8901527591024749
            lookup['models']['distance_R'].update(id='B2_distance', center='original_prediction')
            lookup['models']['distance_r68'].update(id='R68_distance', center='original_prediction')
            frozen = root/'frozen.json'
            frozen.write_text(json.dumps(lookup))
            args = parser().parse_args(['--data-root', str(root), '--frame-list', str(frames),
                '--frozen-lookup', str(frozen), '--output-dir', str(root/'out'), '--max-frames', '2'])
            with patch.dict(sys.modules, {'pcdet.datasets.augmentor': package}), patch(
                    'tools.experiments.v10.run_s0_group_check.load_project', return_value=(cfg, factory, RNG())):
                run(args)
            summary = json.loads((root/'out/summary.json').read_text())
            self.assertEqual(summary['status'], 'SMOKE_ONLY')
            self.assertEqual(summary['frames'], 2)
            self.assertTrue(summary['center_identity_all_passed'])
            self.assertEqual(summary['group_consistency_violations'], 0)
            self.assertEqual(summary['unverified_operators'], [])
            self.assertGreater(summary['database_checks']['num_db_groups_expanded'], 0)
            self.assertEqual(summary['cpu_collated_batches'], 1)
            self.assertTrue((root/'out/per_augmented_range.csv').exists())
            self.assertTrue((root/'out/tests/operator_coverage.json').exists())
            self.assertEqual(len((root/'out/rng_stage_checks.jsonl').read_text().splitlines()), 2)


if __name__ == '__main__':
    unittest.main()
