import unittest

import numpy as np

from .export_road_relative_sparse_features_p1 import (
    FEATURE_NAMES, fit_road_model, proposal_features, road_height)
from .run_road_relative_sparse_evidence_p1 import (
    calibrate_support, cohort_rows, distance_labels, support_mask)


class RoadRelativeFeatureTest(unittest.TestCase):

    def test_flat_road_height_and_features(self):
        xs, ys = np.meshgrid(np.linspace(8, 12, 5), np.linspace(-2, 2, 5))
        ground = np.column_stack((xs.ravel(), ys.ravel(),
                                  np.full(xs.size, -1.5)))
        model = fit_road_model(ground, [10, 0])
        self.assertTrue(model['used_local'])
        heights = road_height(np.asarray([[10., 0., -1.0], [10., 0., 0.0]]),
                              model['coefficients'])
        self.assertTrue(np.allclose(heights, [0.5, 1.5]))

        # Last column is the source tag: 1=VP, 2=real LiDAR.
        points = np.asarray([
            [10., 0., -1.0, 1.], [10., 0., 0.0, 1.],
            [10., .2, -.5, 2.], [10., -.2, .2, 2.],
        ])
        box = np.asarray([10., 0., -.5, 4., 2., 2., 0.])
        vector, vp_count, lidar_count = proposal_features(
            points, box, .8, ground)
        self.assertEqual(vp_count, 2)
        self.assertEqual(lidar_count, 2)
        self.assertEqual(len(vector), len(FEATURE_NAMES))
        self.assertAlmostEqual(
            vector[FEATURE_NAMES.index('box_bottom_road_height')], 0.0,
            places=5)


class FrozenProtocolTest(unittest.TestCase):

    @staticmethod
    def bundle():
        frames, proposals = 4, 40
        frame_id = np.asarray(['000001', '000002', '000003', '000004'])
        valid = np.ones((frames, proposals), dtype=bool)
        matched = np.zeros_like(valid)
        matched[:, ::2] = True
        boxes = np.zeros((frames, proposals, 7), dtype=np.float32)
        boxes[..., 0] = np.repeat(np.asarray([5, 20, 35, 50]), 10)
        boxes[..., 3:6] = [4, 2, 2]
        scores = np.tile(np.linspace(.1, .8, proposals), (frames, 1))
        vp = np.tile(np.arange(proposals) % 10, (frames, 1)).astype(np.int32)
        lidar = vp.copy()
        return {
            'export': {
                'frame_id': frame_id, 'valid': valid, 'matched': matched,
                'initial_rois': boxes, 'proposal_scores': scores,
            },
            'sidecar': {'vp_count': vp, 'lidar_count': lidar},
        }

    def test_distance_labels(self):
        labels = distance_labels(np.asarray([0, 14.9, 15, 29.9, 30, 44.9, 45]))
        self.assertEqual(labels.tolist(), [0, 0, 1, 1, 2, 2, 3])

    def test_thresholds_are_calibration_only_and_strict(self):
        bundle = self.bundle()
        thresholds = calibrate_support(bundle, bundle['export']['frame_id'], 20)
        self.assertEqual(len(thresholds), 4)
        mask = support_mask(bundle, thresholds)
        for row in thresholds:
            self.assertIn('vp_p20', row)
            self.assertIn('lidar_p20', row)
        # Equality to P20 is deliberately not low support.
        labels = distance_labels(np.linalg.norm(
            bundle['export']['initial_rois'][..., :2], axis=2))
        for distance_index, threshold in enumerate(thresholds):
            equal = ((labels == distance_index)
                     & (bundle['sidecar']['vp_count'] == threshold['vp_p20']))
            self.assertFalse(np.any(mask & equal))

    def test_case_control_cohort_is_balanced(self):
        bundle = self.bundle()
        low = np.ones_like(bundle['export']['valid'])
        cohort = cohort_rows(
            bundle, bundle['export']['frame_id'], low,
            np.asarray([.3, .6]), np.asarray([2., 3.]), 'unit-test')
        self.assertEqual(int(cohort['labels'].sum()), len(cohort['labels']) // 2)
        self.assertEqual(cohort['matched_per_class'], len(cohort['labels']) // 2)


if __name__ == '__main__':
    unittest.main()
