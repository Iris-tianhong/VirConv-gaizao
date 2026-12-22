"""S0-P invariants; numpy reference is test-only, never a project fallback."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .export_g1a import save_npz, write_json, digest
from .run_s0_geometry_check import frozen_scales, run, parser
from .ray_expansion_s0 import (load_calibration_class, make_groups, select_groups,
    transform_groups, geometry_diagnostic, voxel_mapping, coord_keys,
    numpy_voxelize_test_only, add_side_voxels, validate_identity, proportional_capacity)


def calibration():
    # Nonzero projection offsets and nontrivial camera->LiDAR mapping catch the
    # simplified pinhole / LiDAR-range displacement mistakes.
    return load_calibration_class()({'P2': np.array([[700., 0, 600, -140], [0, 710., 170, 71], [0, 0, 1., 0]], dtype=np.float32),
        'R0': np.eye(3, dtype=np.float32),
        'Tr_velo2cam': np.array([[0, -1., 0, .3], [0, 0, -1., -.2], [1., 0, 0, .1]], dtype=np.float32)})


class S0Tests(unittest.TestCase):
    def setUp(self):
        self.calib = calibration()
        self.size = [.1, .1, .1]
        self.limits = [0, -5, -5, 100, 5, 5]
        self.points = np.column_stack([np.arange(10, 19, dtype=np.float32) + .03,
            np.ones(9) * .13, np.ones(9) * -.87, np.arange(9) + .5,
            np.ones((9, 3)) * 80, np.ones(9)]).astype(np.float32)
        self.base = numpy_voxelize_test_only(self.points, self.size, self.limits)

    def build(self, radius=1.):
        return make_groups(self.points, self.calib, radius)

    def expand(self, group, beta=.5, cap=100):
        return add_side_voxels(self.base, group, self.size, self.limits, beta, cap)

    def test_T1_baseline_center_only_identity(self):
        group = self.build()
        np.testing.assert_array_equal(group['points'][:, 0], self.points)
        separate = numpy_voxelize_test_only(group['points'][:, 0], self.size, self.limits)
        self.assertTrue(all(validate_identity(self.base, separate).values()))

    def test_T2_zero_radius_full_tensor_identity_even_with_cap(self):
        group = self.build(0.)
        # Explicitly test centers removed by the ORIGINAL cap. Zero radius must
        # not bring them back as nominally new side voxels.
        capped = numpy_voxelize_test_only(self.points, self.size, self.limits, max_voxels=3)
        final, stats, _, _ = add_side_voxels(capped, group, self.size, self.limits, .5, 30)
        validate_identity(capped, final)
        self.assertEqual(stats['num_center_cap_excluded_groups'], 6)

    def test_T3_zero_budget_full_tensor_identity(self):
        final, _, _, _ = self.expand(self.build(), beta=0.)
        validate_identity(self.base, final)

    def test_T4_preserve_center_tensor_and_features_with_sides(self):
        original = {key: value.copy() for key, value in self.base.items()}
        final, stats, _, _ = self.expand(self.build(.43))
        self.assertGreater(stats['num_hardware_kept_side_voxels'], 0)
        validate_identity(original, {key: value[:len(self.base['coords'])] for key, value in final.items()})
        validate_identity(original, self.base)

    def test_T5_whole_group_selection(self):
        groups = self.build()
        mask = np.random.RandomState(1024).rand(len(self.points)) > .5
        chosen = select_groups(groups, np.flatnonzero(mask))
        np.testing.assert_array_equal(chosen['source_vp_id'], np.flatnonzero(mask))
        np.testing.assert_array_equal(chosen['points'], groups['points'][mask])
        np.testing.assert_array_equal(chosen['hypothesis_type'], np.tile([0, 1, 2], (mask.sum(), 1)))

    def test_T6_shared_rotation_scale_flip_translation(self):
        angle = .32
        r = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.]])
        matrix = np.eye(4)
        matrix[:3, :3] = 1.04 * r.dot(np.diag([1, -1, 1]))
        matrix[:3, 3] = [.5, -.7, .2]
        original = self.build(.4)
        result = transform_groups(original, matrix)
        for h in (1, 2):
            delta = original['points'][:, h, :3] - original['points'][:, 0, :3]
            moved = result['points'][:, h, :3] - result['points'][:, 0, :3]
            np.testing.assert_allclose(moved, delta.dot(matrix[:3, :3].T), atol=2e-6)
        np.testing.assert_array_equal(result['source_distance_bin'], original['source_distance_bin'])

    def test_T7_complete_calibration_camera_z_not_ray_range(self):
        groups = self.build(.7)
        uv, z = self.calib.lidar_to_img(self.points[:, :3])
        expected = self.calib.rect_to_lidar(self.calib.img_to_rect(uv[:, 0], uv[:, 1], z + .7))
        np.testing.assert_allclose(groups['points'][:, 2, :3], expected, atol=1e-6)
        _, side_z = self.calib.lidar_to_img(groups['points'][:, 2, :3])
        np.testing.assert_allclose(side_z - z, .7, atol=2e-6)
        np.testing.assert_array_equal(groups['points'][:, 2, 3:], self.points[:, 3:])

    def test_T8_thousand_rays_with_project_api(self):
        rng = np.random.RandomState(1024)
        points = np.zeros((1000, 8), dtype=np.float32)
        points[:, :3] = np.column_stack([rng.uniform(2, 70, 1000), rng.uniform(-5, 5, 1000), rng.uniform(-3, 1, 1000)])
        group = make_groups(points, self.calib, .4)
        result = geometry_diagnostic(group, self.calib)
        self.assertEqual(result['num_checked'], 1000)
        self.assertTrue(result['ray_ordered'])
        self.assertLess(result['ray_sine_max'], .0001)
        self.assertLess(result['camera_z_offset_error_max_m'], 1e-5)

    def test_T9_unique_new_budget_and_center_overlap_exclusion(self):
        final, stats, ranges, _ = self.expand(self.build(.05))
        keys = coord_keys(final['coords'], self.size, self.limits)
        self.assertEqual(len(keys), len(np.unique(keys)))
        self.assertEqual(stats['num_raw_side_voxels'], stats['num_unique_new_side_voxels'] + stats['num_side_overlap_center_voxels'])
        for r in ranges:
            self.assertLessEqual(r['hardware_kept'], int(.5 * r['center_voxels']))

    def test_T10_cross_bin_voxel_ownership_ties_and_point_overflow(self):
        pts = self.points[:4].copy()
        pts[:, 0] = [10.03, 11.03, 30.03, 31.03]
        base = numpy_voxelize_test_only(pts, self.size, self.limits)
        group = make_groups(pts, self.calib, 1.)
        # 4 contributions from each bin to one NEW coordinate: tie -> bin 0.
        group['points'][:, 1:, :3] = [50.03, .13, -.87]
        final, stats, ranges, metadata = add_side_voxels(base, group, self.size, self.limits, .5, 100)
        self.assertEqual(stats['num_unique_new_side_voxels'], 1)
        self.assertEqual(ranges[0]['unique_new_side_voxels'], 1)
        self.assertEqual(ranges[1]['unique_new_side_voxels'], 0)
        self.assertEqual(stats['side_point_overflow_count'], 3)
        self.assertEqual(final['num_points'][-1], 5)
        np.testing.assert_array_equal(metadata['source_vp_id'][0], [0, 0, 1, 1, 2])
        np.testing.assert_array_equal(metadata['hypothesis_type'][0], [1, 2, 1, 2, 1])

    def test_T11_hardware_capacity_never_removes_centers(self):
        final, stats, _, _ = self.expand(self.build(), cap=len(self.base['coords']))
        validate_identity(self.base, final)
        self.assertTrue(stats['side_hardware_limited'])
        quotas = proportional_capacity([5, 3, 2, 0], 4)
        np.testing.assert_array_equal(quotas, [2, 1, 1, 0])
        self.assertEqual(quotas.sum(), 4)

    def test_T12_deterministic_tensors_metadata_and_budget(self):
        first = self.expand(self.build())
        second = self.expand(self.build())
        validate_identity(first[0], second[0])
        self.assertEqual(first[1:3], second[1:3])
        for key in first[3]:
            np.testing.assert_array_equal(first[3][key], second[3][key])

    def test_invalid_depth_and_boundary_keep_original_center(self):
        group = self.build(20.)
        final, stats, _, _ = self.expand(group)
        self.assertEqual(stats['num_side_invalid_depth'], len(self.points))
        validate_identity(self.base, {key: value[:len(self.base['coords'])] for key, value in final.items()})

    def test_incorrect_baseline_slot_order_is_rejected(self):
        wrong = {key: value.copy() for key, value in self.base.items()}
        wrong['voxels'][0, 0, 3] += 1
        with self.assertRaises(AssertionError):
            add_side_voxels(wrong, self.build(), self.size, self.limits)

    def test_frozen_lookup_not_affected_by_test_GT(self):
        with tempfile.TemporaryDirectory() as temporary:
            g1a, g1b = frozen_fixture(Path(temporary))
            before = frozen_scales(g1b, g1a)
            # A corrupt or changed TEST GT file must not even be opened when
            # deriving fixed radius. Only the FIT hashes/population are read.
            (g1a / 'virtual_points/000003.npz').write_bytes(b'changed test GT')
            after = frozen_scales(g1b, g1a)
            self.assertEqual(before, after)
            with np.load(str(g1a / 'virtual_points/000001.npz')) as rows:
                changed = {key: rows[key] for key in rows.files}
            changed['distance'] += 1
            save_npz(g1a / 'virtual_points/000001.npz', changed)
            with self.assertRaises(ValueError):
                frozen_scales(g1b, g1a)


def frozen_fixture(root):
    g1a, g1b = root / 'g1a', root / 'g1b'
    config = {'mode': 'independent', 'smoke_only': False, 'frame_ids': ['000001', '000002', '000003'],
              'gt_manifest': {'000001': {'sequence': 'fit_a'}, '000002': {'sequence': 'fit_b'}, '000003': {'sequence': 'test_c'}}}
    write_json(g1a / 'export_config.json', config)
    hashes = {}
    for i, frame in enumerate(config['frame_ids']):
        rows = {'population': np.ones(2, dtype=np.uint8), 'is_detector_vp': np.ones(2, dtype=bool),
                'valid_gt': np.ones(2, dtype=bool), 'is_input_observed': np.zeros(2, dtype=bool),
                'distance': np.array([10., 20.]) + i * 10}
        path = g1a / 'virtual_points' / (frame + '.npz')
        save_npz(path, rows)
        hashes[frame] = digest(path)
    model = {'kind': 'linear', 'knots_m': [5, 75], 'values_m': [.1, 3.], 'tau': .97,
             'floor_m': .01, 'bias_curve': None, 'center': 'original_prediction'}
    write_json(g1b / 'models.json', {'models': {'B2_distance': model, 'R68_distance': dict(model, values_m=[.05, 1.2])}})
    write_json(g1b / 'split.json', {'fit': ['fit_a', 'fit_b'], 'calibration': [], 'test': ['test_c']})
    write_json(g1b / 'summary.json', {'status': 'COMPLETE', 'point_counts': {'fit': 4}})
    write_json(g1b / 'protocol.json', {'export_config_sha256': digest(g1a / 'export_config.json'), 'row_sha256': hashes})
    return g1a, g1b


class TestBaselineFixture:
    """Runner I/O fixture; not evidence of actual spconv baseline equivalence."""
    def __init__(self, cfg, root):
        self.voxel_size, self.limits = [.1, .1, .1], [0, -5, -5, 100, 5, 5]
        self.baseline_cap, self.max_points, self.rot_num = 100, 5, 2
        self.mm_path = 'velodyne_depth'

    def fov_mask(self, raw, calib, shape):
        return np.ones(len(raw), dtype=bool)

    def matrix(self, view):
        mat = np.eye(4)
        mat[1, 1] = -1 if view else 1
        mat[0, 3] = .17 if view else 0
        return mat

    def transform(self, groups, view, result):
        return transform_groups(groups, self.matrix(view))

    def prepare(self, raw, raw_ids, calib, seed, trace=False):
        result, captured = {}, {}
        selected = np.random.RandomState(seed).permutation(len(raw))[:6]
        pts = raw[selected].copy()
        for view in range(self.rot_num):
            mat = self.matrix(view)
            moved = pts.copy()
            moved[:, :3] = np.dot(pts[:, :3], mat[:3, :3].T) + mat[:3, 3]
            suffix = '' if view == 0 else str(view)
            block = numpy_voxelize_test_only(moved, self.voxel_size, self.limits, max_voxels=self.baseline_cap)
            for modal in ('', '_mm'):
                for key, base_key in (('voxels', 'voxels'), ('voxel_coords', 'coords'), ('voxel_num_points', 'num_points')):
                    result[key + modal + suffix] = block[base_key].copy()
            captured[view] = np.column_stack([moved[:, :7], raw_ids[selected], moved[:, 7]])
        return result, captured


class ReportTests(unittest.TestCase):
    def test_cpu_runner_outputs_and_real_golden_contract(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            g1a, g1b = frozen_fixture(root)
            data = root / 'training'
            for sub in ('velodyne_depth', 'calib', 'image_2'):
                (data / sub).mkdir(parents=True)
            cfg = root / 'cfg.yaml'
            cfg.write_text('synthetic I/O fixture only', encoding='utf-8')
            frames = root / 'val.txt'
            frames.write_text('000001\n000002\n000003\n', encoding='utf-8')
            cal = calibration()
            content = '\n'.join(name + ': ' + ' '.join(str(x) for x in value.ravel())
                                for name, value in (('P2', cal.P2), ('P3', cal.P2), ('R0_rect', cal.R0), ('Tr_velo_to_cam', cal.V2C)))
            points = np.column_stack([np.arange(10, 19) + .03, np.ones(9) * .13, np.ones(9) * -.87,
                                     np.ones((9, 4)), np.ones(9)]).astype(np.float32)
            for frame in ('000001', '000002', '000003'):
                np.save(str(data / 'velodyne_depth' / (frame + '.npy')), points)
                (data / 'calib' / (frame + '.txt')).write_text(content, encoding='utf-8')
                Image.new('RGB', (1242, 375)).save(str(data / 'image_2' / (frame + '.png')))
            args = parser().parse_args(['--detpath', str(data), '--frame-list', str(frames), '--cfg-file', str(cfg),
                '--g1a-input-dir', str(g1a), '--g1b-dir', str(g1b), '--output-dir', str(root / 'out'), '--max-frames', '2'])
            with patch('tools.experiments.v10.run_s0_geometry_check.ProjectBaseline', TestBaselineFixture):
                summary = run(args)
                self.assertEqual(summary['decision'], 'SMOKE_ONLY')
                self.assertEqual(summary['identity_checked_frame_views'], 4)
                self.assertTrue(all(summary['baseline_identity'].values()))
                self.assertTrue((args.output_dir / 'distance_R/per_range.csv').stat().st_size > 100)
                self.assertEqual(len(json.loads((args.output_dir / 'tests/real_data_invariants.json').read_text())['checks']), 12)
                original = args.output_dir
                args.output_dir = root / 'again'
                args.golden_dir = original / 'tests'
                second = run(args)
                self.assertEqual(summary['models'], second['models'])
                points[0, 3] += 1
                np.save(str(data / 'velodyne_depth/000001.npy'), points)
                args.output_dir = root / 'changed'
                with self.assertRaises(ValueError):
                    run(args)


if __name__ == '__main__':
    unittest.main()
