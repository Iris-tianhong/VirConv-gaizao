import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from .export_v6_evidence_support import PointCapture
from .v6_evidence_support import (
    SUPPORT_REPLAY_KEYS, check_replay, count_points, decide_p2, features11,
    support_features,
)
from .run_v6_p2a import probability, make_route, fit
from .v6_xy_predictability import FEATURE_NAMES


class EvidenceSupportTests(unittest.TestCase):
    def test_support_replay_scope_is_stage0_only(self):
        self.assertEqual(SUPPORT_REPLAY_KEYS, (
            'frame_id', 'proposal_id', 'initial_rois', 'valid',
            'proposal_scores',
        ))
        self.assertNotIn('boxes_f', SUPPORT_REPLAY_KEYS)
        self.assertNotIn('boxes_p', SUPPORT_REPLAY_KEYS)

    def test_oriented_boxes_and_overlaps_and_padding(self):
        boxes = np.array([[0, 0, 0, 4, 2, 2, 0],
                          [0, 0, 0, 4, 2, 2, np.pi / 2],
                          [0, 0, 0, 0, 0, 0, 0]], dtype=float)
        points = np.array([[1.5, 0, 0], [0, 1.5, 0], [0, 0, .5], [0, 0, 3]])
        np.testing.assert_array_equal(count_points(points, boxes, [True, True, False]), [2, 2, 0])
        np.testing.assert_array_equal(count_points(np.empty((0, 3)), boxes, [True, True, False]), [0, 0, 0])

    def test_centered_z_inclusive_boundary(self):
        boxes = np.array([[10, 0, 5, 2, 2, 2, 0]])
        points = np.array([[11, 1, 6], [9, -1, 4], [10, 0, 3.99], [10, 0, 6.01]])
        np.testing.assert_array_equal(count_points(points, boxes, [True]), [2])

    def test_mean_then_log_and_ratio_of_means(self):
        n_l = np.array([[0, 3, 6], [0, 0, 0]])
        n_v = np.array([[9, 3, 6], [0, 0, 0]])
        result = support_features(n_l, n_v)
        np.testing.assert_allclose(result, [[np.log(4), np.log(7), 2 / 3], [0, 0, 0]])
        with self.assertRaises(ValueError):
            support_features(n_l - 1, n_v)

    def test_replay_rejects_ids_and_boxes_and_nonfinite_changes(self):
        expected = {'proposal_id': np.array([0, 1]), 'boxes_f': np.ones((2, 7))}
        check_replay(expected, expected)
        with self.assertRaises(ValueError):
            check_replay(expected, {'proposal_id': np.array([1, 0])})
        with self.assertRaises(ValueError):
            check_replay(expected, {'boxes_f': np.ones((2, 7)) + 1e-4})
        with self.assertRaises(ValueError):
            check_replay(expected, {'boxes_f': np.full((2, 7), np.nan)})

    def test_join_never_changes_first_eight_and_rejects_wrong_frames(self):
        export = {'frame_id': np.array(['1']), 'proposal_id': np.array([[0, 1]]),
                  'seed': np.array(1024), 'split_sha256': np.array('abc'),
                  'features': np.arange(16).reshape(1, 2, 8), 'valid': np.array([[True, True]])}
        side = {k: export[k].copy() for k in ('frame_id', 'proposal_id', 'seed', 'split_sha256')}
        side.update(n_l=np.ones((1, 2, 3), dtype=int), n_v=np.ones((1, 2, 3), dtype=int))
        result = features11(export, side)
        np.testing.assert_array_equal(result[..., :8], export['features'])
        self.assertEqual(result.shape, (1, 2, 11))
        side['frame_id'] = np.array(['2'])
        with self.assertRaises(ValueError):
            features11(export, side)

    def test_capture_copies_before_encoder_and_restores(self):
        def original(data_dict):
            data_dict['points'][:] = -99
            return data_dict
        encoder = SimpleNamespace(forward=original)
        capture = PointCapture(SimpleNamespace(point_feature_encoder=encoder))
        data = {'frame_id': '000001', 'transform_param': np.array([[0, 0, 1]]),
                'points': np.ones((2, 4)), 'points_mm': np.zeros((3, 4))}
        result = encoder.forward(data)
        self.assertIs(result, data)
        saved = capture.take('000001')
        np.testing.assert_array_equal(saved['points'][0][0], np.ones((2, 3)))
        self.assertTrue((data['points'] == -99).all())
        capture.close()
        self.assertIs(encoder.forward, original)

    def test_serialized_11d_model_matches_sklearn(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        rng = np.random.RandomState(9)
        x = rng.randn(200, 11)
        y = (x[:, 8] + x[:, 9] > 0).astype(int)
        scaler = StandardScaler().fit(x[:150])
        model = LogisticRegression().fit(scaler.transform(x[:150]), y[:150])
        cfg = {'feature_names': list(range(11)), 'mean': scaler.mean_, 'scale': scaler.scale_,
               'coefficient': model.coef_[0], 'intercept': model.intercept_[0]}
        np.testing.assert_allclose(probability(x[150:].reshape(5, 10, 11), cfg).reshape(-1),
                                   model.predict_proba(scaler.transform(x[150:]))[:, 1], atol=1e-12)
        scores = probability(x, cfg)
        self.assertFalse(make_route(scores, np.ones(200, dtype=bool), 'inf').any())
        self.assertTrue(make_route(scores, np.ones(200, dtype=bool), '-inf').all())

    def test_weak_boundary_and_safety_and_increment(self):
        def rows(a, b):
            return [{'seed': seed, 'p1': {'3d_moderate': 80.0},
                     'p2a': {'3d_moderate': 80 + r, 'delta_3d_moderate': r,
                             'delta_3d_hard': 0, 'delta_bev_moderate': 0, 'recovery': r}}
                    for seed, r in ((1024, a), (2048, b))]
        self.assertEqual(decide_p2(rows(.30, .30))['outcome'], 'strong_go')
        self.assertEqual(decide_p2(rows(.30, .20))['outcome'], 'weak_go')
        self.assertEqual(decide_p2(rows(.30, .199))['outcome'], 'no_go')
        unsafe = rows(.5, .5)
        unsafe[0]['p2a']['delta_3d_hard'] = -.201
        self.assertEqual(decide_p2(unsafe)['outcome'], 'no_go')

    def test_fit_uses_train_only_and_calibrates_without_heldout(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        rng = np.random.RandomState(31)
        x = rng.randn(10, 4, 11)
        ids = np.array([str(i) for i in range(10)])
        valid = np.ones((10, 4), dtype=bool)
        labels = (x[..., 0] + x[..., 8] > 0).astype(np.uint8)
        train = np.arange(10)[:, None] < 6
        train = train & valid
        scaler = StandardScaler().fit(x[train, :8])
        model = LogisticRegression(penalty='l2', C=1., class_weight=None, solver='lbfgs', max_iter=2000)
        model.fit(scaler.transform(x[train, :8]), labels[train])
        base = {'3d_easy': 80., '3d_moderate': 80., '3d_hard': 80., 'bev_moderate': 80.}
        old = {'status': 'frozen', 'trained_seed': 1024, 'split_sha256': 'abc',
               'feature_names': list(FEATURE_NAMES), 'export_source_hashes': {'a': 'b'},
               'scaler': {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist()},
               'logistic': {'coefficient': model.coef_[0].tolist(), 'intercept': float(model.intercept_[0]), 'threshold': 'inf'},
               'calibration': {'f_f': base, 'logistic_best': base}}
        split = {'explore_train': list(ids[:6]), 'calibration': list(ids[6:8]), 'held_out': list(ids[8:]), 'sha256': 'abc'}
        export = {'seed': np.array(1024), 'frame_id': ids, 'valid': valid, 'route_label': labels,
                  'matched': valid.copy(), 'gain': np.where(labels, .02, -.01)}
        status = {'p1_source_hashes': {'a': 'b'}, 'support_source_hashes': {'c': 'd'}}
        calls = []

        def fake_eval(dataset, post, positions, data, frames, route):
            calls.append(list(frames))
            ap = 80. + float(route[6:8].mean())
            return '', {k: ap for k in base}, []

        with tempfile.TemporaryDirectory(dir=Path.cwd() / 'output') as temp:
            root = Path(temp)
            (root / 'frozen_policy.json').write_text(json.dumps(old), encoding='utf-8')
            out = root / 'new'
            out.mkdir()
            args = SimpleNamespace(p1_fit_dir=str(root))
            module = 'tools.experiments.run_v6_p2a.'
            with patch(module + 'load_paired', return_value=(export, x, split, status)), \
                    patch(module + 'evaluate_bases', return_value=(None, None, None, Mock(), base, base, {})), \
                    patch(module + 'evaluate_route', side_effect=fake_eval), \
                    patch(module + 'extract_detection_row', side_effect=lambda r: r):
                fit(args, out)
            saved = json.loads((out / 'frozen_policy.json').read_text())
            expected = StandardScaler().fit(x[train])
            np.testing.assert_allclose(saved['p2a']['mean'], expected.mean_)
            self.assertEqual(saved['p1']['threshold'], 'inf')
            self.assertEqual(saved['trained_seed'], 1024)
            self.assertTrue(calls and all(c == split['calibration'] for c in calls))


if __name__ == '__main__':
    unittest.main()
