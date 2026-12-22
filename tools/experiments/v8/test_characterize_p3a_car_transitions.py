import json
import unittest

import numpy as np

from tools.experiments.v8.characterize_p3a_car_transitions import (
    best_prediction_per_gt, json_default, point_support, transition_state)


class P3ACarTransitionTest(unittest.TestCase):
    def test_numpy_statistics_are_json_serializable(self):
        payload = {
            'count': np.int64(3), 'ratio': np.float32(0.25),
            'flags': np.asarray([True, False]),
        }
        restored = json.loads(json.dumps(payload, default=json_default))
        self.assertEqual(restored, {
            'count': 3, 'ratio': 0.25, 'flags': [True, False]})

    def test_transition_states(self):
        self.assertEqual(transition_state(0.8, 0.9, 0.7), 'keep')
        self.assertEqual(transition_state(0.8, 0.6, 0.7), 'lost')
        self.assertEqual(transition_state(0.6, 0.8, 0.7), 'rescued')
        self.assertEqual(transition_state(0.6, 0.5, 0.7), 'missed_both')

    def test_point_support_uses_source_tag_and_scaled_box(self):
        points = np.asarray([
            [0.0, 0.0, 0.0, 1.0],
            [0.5, 0.0, 0.0, 2.0],
            [4.0, 0.0, 0.0, 1.0],
        ])
        box = np.asarray([0, 0, 0, 2, 2, 2, 0], dtype=np.float64)
        self.assertEqual(point_support(points, box, 1.2), (1, 1))

    def test_best_prediction_returns_score_of_best_iou_box(self):
        gt = np.asarray([[10, 0, 0, 4, 2, 2, 0]], dtype=np.float64)
        annotation = {
            'name': np.asarray([b'Car', b'Car']),
            'location': np.asarray([[10.0, 1.0, 0.0], [10.0, 0.0, 0.0]]),
            'dimensions': np.asarray([[4, 2, 2], [4, 2, 2]], dtype=np.float64),
            'rotation_y': np.asarray([0.0, 0.0]),
            'score': np.asarray([0.9, 0.6]),
        }

        def identity_camera_to_lidar(boxes, _calibration):
            return boxes

        # Exercise the selection logic independently from KITTI calibration by
        # temporarily constructing predictions through the same box format.
        from tools.experiments.v8 import characterize_p3a_car_transitions as module
        original = module.car_predictions
        module.car_predictions = lambda _annotation, _calibration: (
            identity_camera_to_lidar(np.concatenate((
                annotation['location'], annotation['dimensions'],
                annotation['rotation_y'][:, None]), axis=1), None),
            annotation['score'])
        try:
            iou, score = best_prediction_per_gt(annotation, object(), gt)
        finally:
            module.car_predictions = original
        self.assertAlmostEqual(iou[0], 1.0)
        self.assertAlmostEqual(score[0], 0.6)


if __name__ == '__main__':
    unittest.main()
