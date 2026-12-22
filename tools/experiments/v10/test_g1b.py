"""Scientific invariants and CPU end-to-end calibration verification."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .calibration_g1b import (pava, curve, fit_models, predict, calibrate,
                              totals_for, metrics_from_totals, paired_bootstrap,
                              make_split, validate_split)
from .export_g1a import save_npz, write_json, digest
from .run_g1b import run


class CalibrationTests(unittest.TestCase):
    def test_pava_weighted_and_endpoint_clamp(self):
        np.testing.assert_allclose(pava([4, 1, 5], [1, 3, 2]), [1.75, 1.75, 5])
        model = dict(curve(np.array([5, 5, 25, 25]), np.array([3., 3., 1., 1.]),
                           'rmse', 2, .01, True), kind='linear', floor_m=.01)
        x = np.linspace(0, 200, 200)
        self.assertTrue((np.diff(predict(model, x)) >= 0).all())
        self.assertEqual(predict(model, np.array([0.]))[0], predict(model, np.array([5.]))[0])
        self.assertEqual(predict(model, np.array([200.]))[0], predict(model, np.array([75.]))[0])
        self.assertFalse(model['eligible_bins'][1])

    def test_cal_scalar_analytic_and_floor_not_reapplied(self):
        model = {'kind': 'constant', 'constant_m': .01, 'floor_m': .01,
                 'interpretation': 'gaussian_surrogate'}
        e = np.array([.001, .002, .003])
        d = np.ones(3)
        calibrate(model, d, e, d)
        np.testing.assert_allclose(predict(model, d), np.sqrt(np.mean(e**2)))
        radius = dict(model, tau=1., interpretation='empirical_r68')
        calibrate(radius, d, e, d)
        np.testing.assert_allclose(predict(radius, d), np.percentile(e, 68))

    def test_bias_diagnostic_cannot_validate_raw_center(self):
        d = np.full(100, 25.)
        e = np.tile([1., 3.], 50)
        models, bias = fit_models(d, e, d, d, e, d, min_points=10)
        np.testing.assert_allclose(predict(models['B2_distance'], d), np.sqrt(5.))
        np.testing.assert_allclose(predict(models['D_std_bias'], d), 1.)
        self.assertEqual(models['B2_distance']['center'], 'original_prediction')
        self.assertEqual(models['D_std_bias']['center'], 'bias_corrected_diagnostic')
        np.testing.assert_allclose(bias['values_m'], 2.)

    def test_extension_fit_only_covariates_and_far_activation(self):
        rng = np.random.RandomState(19)
        d = np.repeat([20., 40., 65., 75.], 300)
        l = rng.uniform(0, 60, len(d))
        e = rng.normal(size=len(d)) * (1 + (d > 60) * l / 10.)
        models, _ = fit_models(d, e, l, d, e, l, min_points=10)
        base = dict(models['B2_distance'], tau=1.)
        extended = dict(models['B3_distance_lidar'], tau=1.)
        self.assertIn('lidar_edges_px', extended)
        near = np.array([5., 20., 60.])
        np.testing.assert_allclose(predict(base, near), predict(extended, near, np.array([0., 30., 60.])))
        self.assertNotEqual(predict(extended, np.array([70.]), np.array([0.]))[0],
                            predict(extended, np.array([70.]), np.array([60.]))[0])
        # Input arrays never modified, and fitting/calibration are deterministic.
        again, _ = fit_models(d, e, l, d, e, l, min_points=10)
        self.assertEqual(models, again)

    def test_split_pairwise_not_just_triple_intersection(self):
        with self.assertRaises(ValueError):
            validate_split({'fit': ['a', 'b'], 'calibration': ['b', 'c'], 'test': ['d', 'e']}, list('abcde'))
        sequences = ['s{:02}'.format(i) for i in range(45)]
        cov = np.random.RandomState(2).randint(1, 100, size=(45, 6))
        split = make_split(sequences, cov, 1024)
        self.assertEqual([len(split[p]) for p in ('fit', 'calibration', 'test')], [27, 9, 9])
        self.assertEqual(split, make_split(sequences, cov, 1024))
        validate_split(split, sequences)
        self.assertTrue(set(split['fit']).isdisjoint(split['test']))

    def test_pooled_sequence_bootstrap_matches_explicit_resampling(self):
        e = np.array([1., 2., 4., 3., 2.])
        cluster = np.array([0, 0, 1, 2, 2])
        a = totals_for(e, np.ones(5) * 2, cluster, 3)
        b = totals_for(e, np.ones(5) * 3, cluster, 3)
        result = paired_bootstrap(a, b, 20, 77)
        rng = np.random.RandomState(77)
        delta = []
        for _ in range(20):
            sampled = rng.randint(3, size=3)
            indices = np.concatenate([np.flatnonzero(cluster == i) for i in sampled])
            aa = metrics_from_totals(totals_for(e[indices], np.ones(len(indices)) * 2, np.zeros(len(indices), dtype=int), 1).sum(axis=0))
            bb = metrics_from_totals(totals_for(e[indices], np.ones(len(indices)) * 3, np.zeros(len(indices), dtype=int), 1).sum(axis=0))
            delta.append(aa['nll'] - bb['nll'])
        np.testing.assert_allclose(result['nll']['ci95'], np.percentile(delta, [2.5, 97.5]))

    def test_end_to_end_frozen_models_and_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'export'
            out = Path(temporary) / 'analysis'
            frames = ['{:06d}'.format(i) for i in range(15)]
            mapping = {frame: {'sequence': 'sequence_' + frame} for frame in frames}
            write_json(root / 'export_config.json', {'frame_ids': frames, 'gt_manifest': mapping,
                       'mode': 'independent', 'smoke_only': False})
            write_json(root / 'export_summary.json', {'status': 'COMPLETE', 'num_frames': 15})
            rng = np.random.RandomState(33)
            for i, frame in enumerate(frames):
                n = 1000
                d = rng.uniform(1, 100, n).astype(np.float32)
                e = (rng.normal(size=n) * (.1 + d / 30.) + .2).astype(np.float32)
                depth = d * .9
                valid = np.ones(n, dtype=bool)
                valid[::4] = False
                rows = {'population': np.ones(n, dtype=np.int8), 'is_detector_vp': np.ones(n, dtype=bool),
                        'valid_gt': valid, 'is_input_observed': np.zeros(n, dtype=bool),
                        'distance': d, 'nearest_lidar_pixel_dist': rng.uniform(0, 100, n).astype(np.float32),
                        'd_pred': depth, 'd_gt': depth - e, 'signed_error': e,
                        'object_class': np.where(np.arange(n) % 2 == 0, 'Car', ''),
                        'object_id': np.where(np.arange(n) % 2 == 0, 1, -1)}
                path = root / 'virtual_points' / (frame + '.npz')
                save_npz(path, rows)
                write_json(root / 'frames' / (frame + '.json'), {'rows_sha256': digest(path)})
            args = argparse.Namespace(input_dir=root, output_dir=out, split_file=None,
                                      bootstrap=10, seed=1024, min_bin_points=10, scale_floor=.01)
            summary = run(args)
            self.assertEqual(summary['status'], 'COMPLETE')
            self.assertEqual(summary['split_counts'], {'fit': 9, 'calibration': 3, 'test': 3})
            self.assertEqual(summary['point_counts']['test'], 2250)
            self.assertEqual(summary['test']['B2_distance']['overall']['n'], 2250)
            self.assertTrue((out / 'figures' / 'standardized_residual.png').stat().st_size > 1000)
            self.assertTrue((out / 'car_models_diagnostic.json').exists())
            self.assertEqual(len(list((out / 'figures').glob('*.png'))), 6)
            saved = json.loads((out / 'models.json').read_text(encoding='utf-8'))
            self.assertNotIn('B4', saved['models'])
            visibility = json.loads((out / 'gt_visibility.json').read_text(encoding='utf-8'))
            self.assertEqual(visibility['roi_counts']['with_gt']['n'], 11250)
            self.assertEqual(visibility['roi_counts']['without_gt']['n'], 3750)
            self.assertTrue((out / 'per_sequence_error_curves.csv').stat().st_size > 1000)
            with self.assertRaises(ValueError):
                run(args)
            # Change TEST residuals only, keep split fixed: fitted model JSON
            # must stay exactly the same while test metrics change.
            split = json.loads((out / 'split.json').read_text(encoding='utf-8'))
            test_seq = split['test'][0]
            changed_frame = next(frame for frame in frames if mapping[frame]['sequence'] == test_seq)
            path = root / 'virtual_points' / (changed_frame + '.npz')
            with np.load(str(path), allow_pickle=False) as original:
                changed = {key: original[key] for key in original.files}
            changed['signed_error'] *= 3
            changed['d_gt'] = changed['d_pred'] - changed['signed_error']
            save_npz(path, changed)
            write_json(root / 'frames' / (changed_frame + '.json'), {'rows_sha256': digest(path)})
            args.output_dir = Path(temporary) / 'second'
            args.split_file = out / 'split.json'
            second = run(args)
            frozen = json.loads((args.output_dir / 'models.json').read_text(encoding='utf-8'))
            self.assertEqual(saved, frozen)
            self.assertGreater(second['test']['B2_distance']['overall']['nll'], summary['test']['B2_distance']['overall']['nll'])


if __name__ == '__main__':
    unittest.main()
