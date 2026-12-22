"""Validate PR observation against unchanged native evaluator code with CPU IoU fixtures."""

import ast
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import export_s0_pr as audit
from .test_s0_prediction_diagnosis import annotation


def native_fixture():
    source = Path('pcdet/datasets/kitti/kitti_object_eval_python/eval.py')
    tree = ast.parse(source.read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    for node in tree.body:
        node.decorator_list = []
    namespace = dict(np=np)
    exec(compile(ast.fix_missing_locations(tree), str(source), 'exec'), namespace)
    # Native batching/selection/statistics/envelope/AP execute unchanged;
    # only the CUDA overlap calculation uses a known CPU matrix.
    namespace['d3_box_overlap'] = lambda a, b: (a[:, None, 0] == b[None, :, 0]).astype(float)*.85
    return SimpleNamespace(__file__=str(source), **{k: v for k, v in namespace.items() if callable(v)})


def scene(num_gt=80, matched=75, false_positive=True):
    gt = annotation(tuple('Car' for _ in range(num_gt)))
    gt['location'][:, 0] = np.arange(num_gt)
    n = matched+int(false_positive)
    dt = annotation(tuple('Car' for _ in range(n)), prediction=True)
    dt['location'][:, 0] = np.arange(n)
    dt['score'] = np.linspace(.99, .2, n)
    if false_positive:
        dt['location'][-1, 0] = 999.
        dt['score'][-1] = .95
    return gt, dt


class PRTests(unittest.TestCase):
    def test_observation_equals_unmodified_native_evaluator(self):
        official = native_fixture()
        gt, dt = scene()
        old_stats = official.eval_class.__globals__['compute_statistics_jit']
        baseline = official.eval_class([gt, gt], [dt, dt], [0], [1], 2, np.full((1, 3, 1), .7))
        observed = audit.capture_native_pr(official, [gt, gt], [dt, dt])
        np.testing.assert_array_equal(observed['precision_41'], baseline['precision'][0, 0, 0])
        np.testing.assert_array_equal(observed['actual_recall_41'], baseline['recall'][0, 0, 0])
        self.assertEqual(observed['selection_tp'], 150)
        self.assertEqual(observed['num_valid_gt'], 160)
        self.assertIs(official.eval_class.__globals__['compute_statistics_jit'], old_stats)
        self.assertEqual(observed['slots'][0]['ap_contribution_pp'], 0.)
        self.assertAlmostEqual(sum(s['ap_contribution_pp'] for s in observed['slots']), observed['ap_r40'])

    def test_shared_and_one_sided_slot_terms_sum_to_native_ap_difference(self):
        official = native_fixture()
        gt, a = scene(matched=75)
        _, b = scene(matched=73)
        ra = audit.capture_native_pr(official, [gt], [a])
        rb = audit.capture_native_pr(official, [gt], [b])
        delta = audit.decompose(rb, ra)
        self.assertLess(rb['threshold_count'], ra['threshold_count'])
        self.assertLess(delta['reference_only_slots_pp'], 0.)
        self.assertAlmostEqual(sum(delta[k] for k in ('shared_slots_delta_pp', 'target_only_slots_pp', 'reference_only_slots_pp')),
                               rb['ap_r40']-ra['ap_r40'])
        reverse = audit.decompose(ra, rb)
        self.assertAlmostEqual(reverse['target_only_slots_pp'], -delta['reference_only_slots_pp'])
        # Identity is not presented as a same-score comparison.
        self.assertTrue(any(s['actual_recall'] != s['nominal_grid_label'] for s in ra['slots'] if s['active']))

    def test_no_matches_and_empty_predictions_remain_zero_ap(self):
        gt, dt = scene(matched=0, false_positive=False)
        result = audit.capture_native_pr(native_fixture(), [gt], [dt])
        self.assertEqual(result['threshold_count'], 0)
        self.assertEqual(result['selection_tp'], 0)
        self.assertEqual(result['selection_fn'], 80)
        self.assertEqual(result['ap_r40'], 0.)
        self.assertTrue(all(s['actual_recall'] is None for s in result['slots']))

    def test_zero_recall_slot_is_excluded_even_with_full_recall(self):
        gt, dt = scene(num_gt=80, matched=80, false_positive=False)
        result = audit.capture_native_pr(native_fixture(), [gt], [dt])
        self.assertEqual(result['threshold_count'], 41)
        self.assertEqual(result['active_r40_slots'], 40)
        self.assertAlmostEqual(result['ap_r40'], 100.)

    def run_fixture(self, root, mismatch):
        official = native_fixture()
        gt, dt = scene()
        value = audit.capture_native_pr(official, [gt], [dt])['ap_r40']
        provenance = {}
        for variant in 'ABCD':
            folder = root/variant
            folder.mkdir()
            saved = value + (1. if mismatch and variant == 'D' else 0.)
            (folder/'summary.json').write_text(json.dumps({'final_metrics': {'overall': {audit.AP_KEY: saved}}}))
            provenance[variant] = dict(run_dir=str(folder))
        args = SimpleNamespace(runs=[], data_root=root, output_dir=root/'pr')
        inputs = ([{'annos': gt}], {v: [copy.deepcopy(dt)] for v in 'ABCD'}, {'validation_info_sha256': {}}, provenance)
        with patch.object(audit, 'load_inputs', return_value=inputs), \
             patch.dict('sys.modules', {'pcdet.datasets.kitti.kitti_object_eval_python': SimpleNamespace(eval=official)}), \
             patch.object(audit, 'plot_curves'):
            if mismatch:
                with self.assertRaisesRegex(ValueError, 'AP differs'):
                    audit.run(args)
            else:
                audit.run(args)
        return args.output_dir

    def test_complete_artifacts_only_when_saved_ap_is_reproduced(self):
        with tempfile.TemporaryDirectory() as temp:
            out = self.run_fixture(Path(temp), False)
            summary = json.loads((out/'summary.json').read_text())
            self.assertEqual(summary['status'], 'COMPLETE')
            self.assertEqual(summary['contrasts']['C-A']['delta_ap_pp'], 0.)
            self.assertEqual(len((out/'A_pr.csv').read_text().splitlines()), 42)
            self.assertTrue((out/'report.md').exists())
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                audit.run(SimpleNamespace(output_dir=out))

    def test_ap_mismatch_preserves_evidence_but_blocks_decomposition(self):
        with tempfile.TemporaryDirectory() as temp:
            out = self.run_fixture(Path(temp), True)
            summary = json.loads((out/'summary.json').read_text())
            self.assertEqual(summary['status'], 'FAIL')
            self.assertFalse(summary['models']['D']['ap_matches_saved'])
            self.assertEqual(summary['contrasts'], {})
            self.assertTrue((out/'D_pr.json').exists())


if __name__ == '__main__':
    unittest.main()
