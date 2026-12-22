import unittest

from tools.experiments.v7.analyze_distance_confounding import stratified_auc


class TestDistanceConfounding(unittest.TestCase):
    def test_stratified_auc_removes_between_bin_distance_proxy(self):
        rows = [
            {'distance_m': 1.0, 'xy_gain': -0.2, 'cue': 0.0},
            {'distance_m': 2.0, 'xy_gain': 0.2, 'cue': 0.0},
            {'distance_m': 6.0, 'xy_gain': -0.2, 'cue': 10.0},
            {'distance_m': 7.0, 'xy_gain': 0.2, 'cue': 10.0},
        ]
        bins = [(0.0, 5.0, 'near'), (5.0, 10.0, 'far')]
        result = stratified_auc(rows, 'cue', 0.01, bins)
        self.assertAlmostEqual(
            result['stratified_auc_higher_value_predicts_harm'], 0.5)

    def test_stratified_auc_keeps_within_bin_signal(self):
        rows = [
            {'distance_m': 1.0, 'xy_gain': -0.2, 'cue': 0.0},
            {'distance_m': 2.0, 'xy_gain': 0.2, 'cue': 1.0},
            {'distance_m': 6.0, 'xy_gain': -0.2, 'cue': 10.0},
            {'distance_m': 7.0, 'xy_gain': 0.2, 'cue': 11.0},
        ]
        bins = [(0.0, 5.0, 'near'), (5.0, 10.0, 'far')]
        result = stratified_auc(rows, 'cue', 0.01, bins)
        self.assertAlmostEqual(
            result['stratified_auc_higher_value_predicts_harm'], 1.0)


if __name__ == '__main__':
    unittest.main()
