import unittest

import numpy as np

from tools.experiments.v9.road_completion_r1_extreme_sparse import (
    aggregate_patches, evaluate_frame, merge_coverage, summarize)


class ExtremeSparseDiagnosticTest(unittest.TestCase):

    @staticmethod
    def synthetic_road():
        rng, patches = np.random.RandomState(23), []
        counts = {30.: 25, 35.: 25, 40.: 1, 45.: 2, 50.: 3,
                  55.: 8, 60.: 2, 65.: 1}
        for x0, count in counts.items():
            xs = rng.uniform(x0, x0 + 5., count)
            ys = rng.uniform(-2., 0., count)
            zs = .01 * xs - .005 * ys - 1.7 + rng.normal(0., .003, count)
            patches.append(np.column_stack((xs, ys, zs)))
        return np.vstack(patches)

    def test_only_one_to_three_point_targets_are_evaluated(self):
        rows, coverage = evaluate_frame('synthetic', self.synthetic_road())
        self.assertGreater(len(rows), 0)
        self.assertTrue(all(1 <= row['target_point_count'] <= 3 for row in rows))
        self.assertEqual(set(row['method'] for row in rows), {
            'recursive_r05', 'nearest_n4_local', 'nearest_n20_seed'})
        self.assertIn('40-50m', coverage)

    def test_hidden_value_cannot_change_its_prediction(self):
        clean = self.synthetic_road()
        corrupted = clean.copy()
        index = int(np.flatnonzero(corrupted[:, 0] >= 40.)[0])
        corrupted[index, 2] += 10.0
        clean_rows, _ = evaluate_frame('clean', clean)
        corrupt_rows, _ = evaluate_frame('corrupt', corrupted)
        clean_target = [row for row in clean_rows
                        if row['patch_x'] == 7 and row['holdout_index'] == 0]
        corrupt_target = [row for row in corrupt_rows
                          if row['patch_x'] == 7 and row['holdout_index'] == 0]
        self.assertEqual(len(clean_target), 3)
        self.assertEqual(len(corrupt_target), 3)
        for method in {row['method'] for row in clean_target}:
            clean_value = next(row['predicted_z_m'] for row in clean_target
                               if row['method'] == method)
            corrupt_value = next(row['predicted_z_m'] for row in corrupt_target
                                 if row['method'] == method)
            self.assertAlmostEqual(clean_value, corrupt_value)

    def test_summary_is_diagnostic_and_reports_coverage(self):
        rows, coverage = evaluate_frame('synthetic', self.synthetic_road())
        patches = aggregate_patches(rows)
        summary = summarize(patches, merge_coverage([coverage]))
        self.assertTrue(summary['diagnostic_only'])
        self.assertEqual(summary['route_decision'], 'MANUAL_REVIEW')
        self.assertEqual(len(summary['coverage']), 9)
        self.assertGreater(len(summary['aggregate_by_distance_and_point_count']), 0)


if __name__ == '__main__':
    unittest.main()
