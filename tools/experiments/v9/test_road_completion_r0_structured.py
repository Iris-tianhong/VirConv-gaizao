import unittest

import numpy as np

from tools.experiments.v9.analyze_road_completion_r0_counts import analyze
from tools.experiments.v9.road_completion_r0_core import (
    fit_height_plane, reliability_first_guided_fit)
from tools.experiments.v9.road_completion_r0_structured import (
    evaluate_frame_structured, far_density_templates,
    match_template_to_target, summarize_structured)


class StructuredThinningTest(unittest.TestCase):

    @staticmethod
    def synthetic_road():
        rng, patches = np.random.RandomState(11), []
        for x0 in np.arange(20., 70., 5.):
            count = 50 if x0 < 40 else max(3, int(28 - (x0 - 40)))
            xs, ys = rng.uniform(x0, x0 + 5., count), rng.uniform(-2., 0., count)
            zs = .01 * xs - 1.7 + rng.normal(0., .01, count)
            patches.append(np.column_stack((xs, ys, zs)))
        return np.vstack(patches)

    def test_templates_preserve_real_far_counts(self):
        templates = far_density_templates(self.synthetic_road())
        self.assertEqual(set(templates), {'40-50m', '50-60m', '60-70m'})
        counts = [len(layout) for by_y in templates.values()
                  for layouts in by_y.values() for layout in layouts]
        self.assertGreater(max(counts), min(counts))

    def test_matching_is_without_replacement(self):
        road = self.synthetic_road()
        target = road[(road[:, 0] >= 25.) & (road[:, 0] < 30.)]
        selected = match_template_to_target(
            target, (25., 30., -2., 0.),
            np.asarray([[.1, .1], [.2, .2], [.8, .8]]),
            np.random.RandomState(3))
        self.assertEqual(len(np.unique(selected[:, :2], axis=0)), 3)

    def test_structured_end_to_end_and_metadata(self):
        rows = evaluate_frame_structured(
            'synthetic', self.synthetic_road(), 2, np.random.RandomState(5),
            min_full_points=20)
        self.assertGreater(len(rows), 0)
        self.assertEqual(set(row['density_band'] for row in rows),
                         {'40-50m', '50-60m', '60-70m'})
        summary = summarize_structured(rows)
        self.assertEqual(summary['thinning_mode'], 'far_density_matched_structured')
        self.assertEqual(len(summary['aggregate']), 9)
        self.assertFalse(summary['decision_rule']['require_beats_neighbor'])

    def test_extreme_sparse_target_cannot_veto_continuous_sources(self):
        predecessor = fit_height_plane(np.asarray([
            [15., -2., -1.55], [15., 0., -1.55], [20., -2., -1.50],
            [20., 0., -1.50], [17.5, -1., -1.525],
        ]))
        neighbor = fit_height_plane(np.asarray([
            [20., -2., -1.50], [20., 0., -1.50], [25., -2., -1.45],
            [25., 0., -1.45], [22.5, -1., -1.475],
        ]))
        # This three-point plane is deliberately catastrophic and would make
        # target-vs-neighbor similarity zero.
        sparse_points = np.asarray([
            [25.1, -1.9, -1.44], [25.2, -.1, -1.43], [29.8, -1., 4.0],
        ])
        sparse = fit_height_plane(sparse_points)
        guided, diagnostics = reliability_first_guided_fit(
            sparse_points, sparse, neighbor, predecessor,
            (25., 30., -2., 0.), (20., 25., -2., 0.))
        self.assertTrue(diagnostics['safeguard_applied'])
        self.assertEqual(diagnostics['guidance_source'],
                         'source_continuity_neighbor')
        self.assertTrue(np.allclose(guided['coefficients'],
                                    neighbor['coefficients']))

    def test_count_diagnostic_detects_crossover(self):
        rows = []
        for count, sparse, neighbor in ((3, .2, .05), (8, .03, .06)):
            for method, error in (('sparse_fit', sparse), ('neighbor', neighbor)):
                rows.append({
                    'frame_id': '1', 'patch_x': 1, 'patch_y': 1,
                    'retention': .1, 'repeat': count, 'method': method,
                    'sparse_point_count': count, 'height_mae_m': error,
                    'angle_error_deg': 1., 'failed': False, 'valid': True,
                })
        cross = {row['point_count_bucket']: row
                 for row in analyze(rows)['paired_crossover']}
        self.assertEqual(cross['N<=3']['neighbor_win_rate'], 1.0)
        self.assertEqual(cross['N=6-10']['neighbor_win_rate'], 0.0)


if __name__ == '__main__':
    unittest.main()
