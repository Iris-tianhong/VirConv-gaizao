import tempfile
import unittest
from pathlib import Path

import numpy as np

from .run_road_prior_objectness_reranking_p2a import (
    ALPHAS, build_far_low_low_route, decide_gate, rerank_scores,
    validate_p1_summary)


class ScoreRerankingTest(unittest.TestCase):

    def test_reranking_changes_only_route_and_uses_logit_formula(self):
        scores = np.asarray([[.2, .5, .8]], dtype=np.float32)
        route = np.asarray([[False, True, True]])
        residual = np.asarray([[10., 1., -1.]])
        output = rerank_scores(scores, route, residual, .5)
        self.assertEqual(output[0, 0], scores[0, 0])
        expected_middle = 1.0 / (1.0 + np.exp(-.5))
        self.assertAlmostEqual(float(output[0, 1]), expected_middle, places=6)
        self.assertLess(output[0, 2], scores[0, 2])

    def test_route_is_far_and_low_low_only(self):
        boxes = np.zeros((1, 4, 7), dtype=np.float32)
        boxes[0, :, 0] = [10, 29.9, 30, 50]
        valid = np.ones((1, 4), dtype=bool)
        bundle = {'export': {
            'frame_id': np.asarray(['000001']), 'valid': valid,
            'initial_rois': boxes,
        }}
        low_low = np.asarray([[True, True, True, False]])
        route = build_far_low_low_route(bundle, low_low, ['000001'])
        self.assertEqual(route.tolist(), [[False, False, True, False]])

    def test_p1_gate_must_be_complete_and_all_passed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'summary.json'
            path.write_text(
                '{"status":"complete","experiment":"VP-GP-P1",'
                '"gate":{"decision":"go","criteria":{"a":true,"b":true}}}',
                encoding='utf-8')
            result = validate_p1_summary(path)
            self.assertEqual(result['gate']['decision'], 'go')


class GateTest(unittest.TestCase):

    def test_strong_gate_requires_road_ap_and_raw_advantage(self):
        rows = []
        aggregates = []
        for seed in ('s1', 's2'):
            for policy, mod, hard, auprc in (
                    ('raw_z', .05, .01, .01),
                    ('road_relative', .10, .02, .03)):
                aggregates.append({
                    'seed_name': seed, 'policy': policy,
                    'moderate_mean': mod, 'hard_mean': hard,
                    'eligible_auprc_delta_mean': auprc,
                })
            for split in range(5):
                rows.extend([
                    {'split_seed': split, 'seed_name': seed, 'policy': 'raw_z',
                     'delta_3d_moderate': .05},
                    {'split_seed': split, 'seed_name': seed,
                     'policy': 'road_relative', 'delta_3d_moderate': .10},
                ])
        gate = decide_gate(rows, aggregates)
        self.assertEqual(gate['decision'], 'strong_pass')
        self.assertEqual(gate['road_moderate_positive_count'], 10)
        self.assertEqual(ALPHAS, (.25, .5, 1.0))


if __name__ == '__main__':
    unittest.main()
