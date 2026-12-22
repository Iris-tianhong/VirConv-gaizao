"""CPU matching/coordinate/provenance tests; native CUDA IoU needs a server run."""

import ast
import copy
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import diagnose_s0_predictions as diagnosis


def annotation(names=('Car',), prediction=False):
    n = len(names)
    result = dict(name=np.array(names), bbox=np.tile([0., 0., 80., 80.], (n, 1)),
                  dimensions=np.tile([4., 2., 2.], (n, 1)),
                  location=np.tile([0., 2., 45.], (n, 1)), rotation_y=np.zeros(n),
                  alpha=np.zeros(n), occluded=np.zeros(n, dtype=int), truncated=np.zeros(n))
    if prediction:
        result.update(score=np.full(n, .8), frame_id='000001')
    return result


def native_cpu_functions():
    path = Path('pcdet/datasets/kitti/kitti_object_eval_python/eval.py')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and
                 node.name in ('clean_data', 'compute_statistics_jit', 'image_box_overlap')]
    for node in tree.body:
        node.decorator_list = []
    ns = dict(np=np)
    exec(compile(ast.fix_missing_locations(tree), str(path), 'exec'), ns)
    return SimpleNamespace(__file__=str(path), **{k: ns[k] for k in
                           ('clean_data', 'compute_statistics_jit', 'image_box_overlap')})


class DiagnosisTests(unittest.TestCase):
    def test_empty_native_prediction_uses_float_name_array(self):
        gt, dt = annotation(), annotation((), prediction=True)
        dt['name'] = np.array([])  # Native exporter uses float64 for empty names.
        diagnosis.validate_annotation(dt, '000001', prediction=True)
        native = native_cpu_functions()
        _, ig, idt, dc = native.clean_data(gt, dt, 0, 1)
        rows = diagnosis.frame_rows('000001', gt, dt, np.array([45.]),
                                    np.zeros((0, 1)), ig, idt, 'moderate')
        self.assertEqual(rows[0]['state'], 'unmatched_05')
        self.assertIsNone(rows[0]['camera_z_m'])
        counts = diagnosis.native_counts(native, gt, dt, np.zeros((0, 1)), ig, idt, dc)
        np.testing.assert_array_equal(counts[(.7, 0.)], [0, 0, 1])

    def test_matching_is_one_to_one_and_prioritizes_strict_over_two_loose(self):
        # Two loose matches cannot displace the sole strict match.
        np.testing.assert_array_equal(diagnosis.geometry_match([[.9, .69], [.69, .1]]), [0, -1])
        # Max-IoU greedy would consume d0-g0 and miss g1; optimal yields two strict.
        np.testing.assert_array_equal(diagnosis.geometry_match([[.9, .8], [.8, .1]]), [1, 0])
        np.testing.assert_array_equal(diagnosis.geometry_match([[.5, .7]]), [-1, 0])
        np.testing.assert_array_equal(diagnosis.geometry_match(np.zeros((0, 2))), [-1, -1])
        self.assertEqual(len(diagnosis.geometry_match(np.zeros((3, 0)))), 0)
        with self.assertRaises(ValueError):
            diagnosis.geometry_match([[np.nan]])

    def test_bottom_center_and_heading_wrap(self):
        gt, dt = annotation(), annotation(prediction=True)
        gt['rotation_y'][0], dt['rotation_y'][0] = np.deg2rad(179), np.deg2rad(-179)
        dt['dimensions'][0, 1] = 4.
        dt['location'][0] = [1., 3., 47.]
        error = diagnosis.box_errors(gt, dt, 0, 0)
        self.assertAlmostEqual(error['camera_y_center_m'], 0.)
        self.assertAlmostEqual(error['camera_z_m'], 2.)
        self.assertAlmostEqual(error['camera_x_m'], 1.)
        self.assertAlmostEqual(error['height_m'], 2.)
        self.assertAlmostEqual(error['yaw_deg'], 2.)

    def test_scores_do_not_change_geometry_and_ignored_boxes_are_excluded(self):
        gt, dt = annotation(), annotation(('Car', 'Car', 'Car'), prediction=True)
        dt['score'] = np.array([.6, .95, .99])
        rows = diagnosis.frame_rows('000001', gt, dt, np.array([45.]),
                                    np.array([[.8], [.6], [1.]]), [0], [0, 0, 1], 'moderate')
        self.assertEqual(rows[0]['prediction_index'], 0)
        self.assertEqual(rows[0]['state'], 'strict_07')
        self.assertTrue(rows[0]['higher_score_loose_than_strict'])
        dt['score'][:] = [.99, .5, .8]
        changed = diagnosis.frame_rows('000001', gt, dt, np.array([45.]),
                                       np.array([[.8], [.6], [1.]]), [0], [0, 0, 1], 'moderate')
        self.assertEqual(changed[0]['prediction_index'], 0)
        self.assertFalse(changed[0]['higher_score_loose_than_strict'])

    def test_paired_errors_exclude_missing_without_erasing_lost_matches(self):
        gt, dt = annotation(('Car', 'Car')), annotation(('Car', 'Car'), prediction=True)
        a = diagnosis.frame_rows('000001', gt, dt, np.array([30., 45.]),
                                  np.diag([.9, .9]), [0, 0], [0, 0], 'moderate')
        b = copy.deepcopy(a)
        b[0]['camera_z_m'] = 2.
        b[1].update(prediction_index=-1, state='unmatched_05', score=None, iou_3d=None)
        for field in diagnosis.ERRORS:
            b[1][field] = None
        result = diagnosis.paired(b, a)
        self.assertEqual(result['common_loose_matches'], 1)
        self.assertEqual(result['common_loose_errors']['camera_z_m']['delta_abs_target_minus_reference']['mean'], 2.)
        self.assertEqual(result['transitions_reference_to_target']['strict_07 -> unmatched_05'], 1)
        with self.assertRaises(ValueError):
            diagnosis.paired(b[:1], a)

    def test_native_statistics_ignore_van_height_and_use_strict_boundary(self):
        native = native_cpu_functions()
        gt, dt = annotation(('Car', 'Van')), annotation(('Car', 'Car', 'Car'), prediction=True)
        dt['bbox'][2, 3] = 20.
        _, ig, idt, dc = native.clean_data(gt, dt, 0, 1)
        counts = diagnosis.native_counts(native, gt, dt, np.array([[.8, 0.], [0., .9], [.9, 0.]]), ig, idt, dc)
        np.testing.assert_array_equal(counts[(.7, 0.)], [1, 0, 0])
        np.testing.assert_array_equal(counts[(.7, .9)], [0, 0, 1])
        boundary = diagnosis.native_counts(native, gt, dt, np.array([[.7, 0.], [0., .9], [0., 0.]]), ig, idt, dc)
        np.testing.assert_array_equal(boundary[(.7, 0.)], [0, 1, 1])

    def test_gt_range_boundaries_and_empty_summary(self):
        gt, dt = annotation(), annotation(prediction=True)
        rows = []
        for v in 'ABCD':
            for difficulty in diagnosis.DIFFICULTIES:
                for i, distance in enumerate([20., 40., 60.]):
                    row = diagnosis.frame_rows(str(i), gt, dt, np.array([distance]),
                                               np.array([[.8]]), [0], [0], difficulty)[0]
                    row['variant'] = v
                    rows.append(row)
        result = diagnosis.summarize(rows)
        self.assertEqual(result['models']['moderate']['0_20']['A']['gt_count'], 0)
        for name in ('20_40', '40_60', '60plus'):
            self.assertEqual(result['models']['moderate'][name]['A']['gt_count'], 1)
        self.assertEqual(result['models']['moderate']['40plus']['A']['gt_count'], 2)
        self.assertIsNone(diagnosis.aggregate([])['strict_coverage'])

    def test_provenance_rejects_frame_reordering_and_gt_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            infos = [dict(point_cloud={'lidar_idx': '000001'}, annos=annotation())]
            info_path = root/'infos.pkl'
            info_path.write_bytes(pickle.dumps(infos))
            protocol = dict(validation_frames=1, validation_info_sha256={'infos.pkl': diagnosis.digest(info_path)},
                            effective_config={'DATA_CONFIG': {'INFO_PATH': {'test': ['infos.pkl']}}})
            dirs = []
            for v in 'ABCD':
                folder = root/v
                (folder/'eval/epoch_60').mkdir(parents=True)
                (folder/'protocol.json').write_text(json.dumps(dict(protocol, variant=v)))
                (folder/'eval/epoch_60/predictions.pkl').write_bytes(pickle.dumps([annotation(prediction=True)]))
                dirs.append(folder)
            with patch.object(diagnosis, 'compare', return_value=({}, {'A': (protocol, {})})):
                self.assertEqual(len(diagnosis.load_inputs(dirs, root)[0]), 1)
                bad = annotation(prediction=True)
                bad['frame_id'] = '000002'
                path = dirs[-1]/'eval/epoch_60/predictions.pkl'
                path.write_bytes(pickle.dumps([bad]))
                with self.assertRaisesRegex(ValueError, 'frame order'):
                    diagnosis.load_inputs(dirs, root)
                info_path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    diagnosis.load_inputs(dirs, root)

    def test_end_to_end_outputs_and_original_predictions_untouched(self):
        native = native_cpu_functions()
        # Geometry backend stub supplies known IoU; all downstream statistics are native CPU source.
        native.d3_box_overlap = lambda boxes, gt: np.full((len(boxes), len(gt)), .8)
        class Calibration:
            def __init__(self, path):
                pass
            def rect_to_lidar(self, xyz):
                return xyz[:, [2, 0, 1]].copy()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'training/calib').mkdir(parents=True)
            (root/'training/calib/000001.txt').write_text('fixture')
            infos = [dict(point_cloud={'lidar_idx': '000001'}, annos=annotation())]
            predictions = {v: [annotation(prediction=True)] for v in 'ABCD'}
            before = pickle.dumps(predictions)
            protocol = dict(validation_info_sha256={'fixture': 'sha'},
                            effective_config={'DATA_CONFIG': {'DATA_SPLIT': {'test': 'val'}}})
            modules = {'pcdet.datasets.kitti.kitti_object_eval_python': SimpleNamespace(eval=native),
                       'pcdet.utils.calibration_kitti': SimpleNamespace(Calibration=Calibration)}
            args = SimpleNamespace(max_frames=None, output_dir=root/'analysis', runs=[], data_root=root)
            with patch.object(diagnosis, 'load_inputs', return_value=(infos, predictions, protocol, {})), \
                 patch.dict('sys.modules', modules):
                diagnosis.run(args)
            summary = json.loads((args.output_dir/'summary.json').read_text())
            self.assertEqual(summary['status'], 'COMPLETE')
            self.assertEqual(summary['models']['moderate']['40_60']['A']['counts']['strict_07'], 1)
            self.assertEqual(len(summary['native_score_sweep']), 96)
            self.assertEqual(before, pickle.dumps(predictions))
            self.assertIn('Paired errors', (args.output_dir/'report.md').read_text())
            self.assertTrue((args.output_dir/'gt_errors.csv').exists())
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                diagnosis.run(args)


if __name__ == '__main__':
    unittest.main()
