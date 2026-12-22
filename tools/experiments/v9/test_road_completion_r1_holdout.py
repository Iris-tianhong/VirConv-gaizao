import unittest

import numpy as np

from tools.experiments.v9.road_completion_r1_holdout import (
    aggregate_patches, evaluate_frame, merge_coverage, summarize)


class RealDistanceHoldoutTest(unittest.TestCase):

    @staticmethod
    def synthetic_road():
        rng, patches = np.random.RandomState(17), []
        for x0 in np.arange(30., 70., 5.):
            count = 25 if x0 < 40. else 8
            xs = rng.uniform(x0, x0 + 5., count)
            ys = rng.uniform(-2., 0., count)
            zs = .01 * xs - .005 * ys - 1.7 + rng.normal(0., .005, count)
            patches.append(np.column_stack((xs, ys, zs)))
        return np.vstack(patches)

    def test_leave_one_out_never_exposes_holdout_to_target_fit(self):
        rows, coverage = evaluate_frame('synthetic', self.synthetic_road())
        self.assertGreater(len(rows), 0)
        for row in rows:
            self.assertEqual(row['input_point_count'], row['patch_point_count'] - 1)
        self.assertEqual(set(row['method'] for row in rows), {
            'sparse_fit', 'neighbor', 'similarity_guided'})
        self.assertIn('40-50m', coverage)

    def test_holdout_value_cannot_change_its_own_prediction(self):
        clean = self.synthetic_road()
        corrupted = clean.copy()
        first_far = int(np.flatnonzero(corrupted[:, 0] >= 40.)[0])
        corrupted[first_far, 2] += 10.0
        clean_rows, _ = evaluate_frame('clean', clean)
        corrupt_rows, _ = evaluate_frame('corrupt', corrupted)
        clean_target = [row for row in clean_rows
                        if row['patch_x'] == 7 and row['holdout_index'] == 0]
        corrupt_target = [row for row in corrupt_rows
                          if row['patch_x'] == 7 and row['holdout_index'] == 0]
        self.assertEqual(len(clean_target), 3)
        self.assertEqual(len(corrupt_target), 3)
        clean_predictions = {row['method']: row['predicted_z_m']
                             for row in clean_target}
        corrupt_predictions = {row['method']: row['predicted_z_m']
                               for row in corrupt_target}
        for method in clean_predictions:
            self.assertAlmostEqual(clean_predictions[method],
                                   corrupt_predictions[method])

    def test_four_point_target_activates_safeguard_in_every_fold(self):
        road = self.synthetic_road()
        mask = ~((road[:, 0] >= 60.) & (road[:, 0] < 65.))
        target = road[(road[:, 0] >= 60.) & (road[:, 0] < 65.)][:4]
        rows, _ = evaluate_frame('synthetic', np.vstack((road[mask], target)))
        selected = [row for row in rows
                    if row['density_band'] == '60-70m'
                    and row['patch_point_count'] == 4]
        self.assertGreater(len(selected), 0)
        self.assertTrue(all(row['safeguard_applied'] for row in selected))

    def test_summary_contains_coverage_and_catastrophic_gate(self):
        rows, coverage = evaluate_frame('synthetic', self.synthetic_road())
        patches = aggregate_patches(rows)
        summary = summarize(patches, merge_coverage([coverage]))
        self.assertEqual(summary['experiment'], 'R1_real_distance_leave_one_out')
        self.assertFalse(summary['synthetic_thinning'])
        self.assertTrue(summary['decision_rule']['require_catastrophic_rate_not_worse'])
        self.assertEqual(len(summary['coverage']), 3)


if __name__ == '__main__':
    unittest.main()
