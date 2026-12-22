import unittest
from types import SimpleNamespace

import numpy as np

from .v6_quick_oracle import (
    DETECTION_ROW_ORDER,
    decide_v6q,
    detection_rows,
    fixed_match,
    matching_summary,
    mechanism_row,
    select_oracle_boxes,
    slice_sufficient,
    validate_alignment,
    validate_equivalence,
)
from .run_v6_quick_oracle import (
    align_gt_metadata,
    boxes_iou3d_gpu_safe,
    filtered_info_gt,
    paired_iou_vectors,
    validate_args,
    variant_batch,
)


def metrics(easy=90.0, moderate=88.0, hard=87.0, bev=93.0):
    return {
        'Car_3d/easy_R40': easy,
        'Car_3d/moderate_R40': moderate,
        'Car_3d/hard_R40': hard,
        'Car_bev/moderate_R40': bev,
    }


class V6QuickOracleTests(unittest.TestCase):
    def test_gt_metadata_alignment_accepts_range_filtered_subset(self):
        info_boxes = np.array([
            [10, 1, 0, 4, 2, 1.5, 0.1],
            [75, 0, 0, 4, 2, 1.5, -0.2],
        ], dtype=np.float32)
        difficulties = np.array([1, 2], dtype=np.int64)

        subset_difficulty, subset_distance = align_gt_metadata(
            info_boxes, difficulties, info_boxes[[0]])
        np.testing.assert_array_equal(subset_difficulty, [1])
        np.testing.assert_allclose(subset_distance, [np.hypot(10, 1)])

        empty_difficulty, empty_distance = align_gt_metadata(
            info_boxes, difficulties, np.zeros((0, 7), dtype=np.float32))
        self.assertEqual(empty_difficulty.shape, (0,))
        self.assertEqual(empty_distance.shape, (0,))

    def test_safe_gpu_iou_skips_cuda_kernel_for_empty_gt(self):
        class TensorStub:
            ndim = 2

            def __init__(self, shape):
                self.shape = shape

            def new_zeros(self, shape):
                return np.zeros(shape, dtype=np.float32)

        proposals = TensorStub((50, 7))
        empty_gt = TensorStub((0, 7))

        def kernel_must_not_run(*_args):
            raise AssertionError('zero-sized CUDA kernel must not be launched')

        result = boxes_iou3d_gpu_safe(proposals, empty_gt, kernel_must_not_run)
        self.assertEqual(result.shape, (50, 0))
        self.assertEqual(result.dtype, np.float32)

    def test_fixed_match_uses_max_gt_and_threshold(self):
        match = fixed_match(np.array([[.61, .20], [.59, .58], [.10, .80]]))
        np.testing.assert_array_equal(match.gt_index, [0, -1, 1])
        np.testing.assert_allclose(match.proposal_iou, [.61, .59, .80])

    def test_fixed_match_handles_empty_gt(self):
        match = fixed_match(np.zeros((3, 0)))
        np.testing.assert_array_equal(match.gt_index, [-1, -1, -1])

    def test_fixed_match_rejects_threshold_sweep(self):
        with self.assertRaisesRegex(ValueError, 'freezes'):
            fixed_match(np.zeros((1, 1)), threshold=.5)

    def test_oracle_changes_only_matched_p_winner(self):
        boxes_f = np.arange(21, dtype=float).reshape(3, 7)
        boxes_p = boxes_f + 100
        selected, use_p = select_oracle_boxes(
            boxes_f, boxes_p, np.array([0, -1, 1]),
            np.array([.60, .20, .75]), np.array([.70, .90, .70]))
        np.testing.assert_array_equal(use_p, [True, False, False])
        np.testing.assert_array_equal(selected[0], boxes_p[0])
        np.testing.assert_array_equal(selected[1:], boxes_f[1:])

    def test_alignment_rejects_proposal_id_difference(self):
        with self.assertRaisesRegex(ValueError, 'proposal_id'):
            validate_alignment(np.array([0, 1]), np.array([0, 2]), np.zeros((2, 7)), np.zeros((2, 7)))

    def test_mechanism_diagnostics(self):
        row = mechanism_row(np.array([.60, .80, .50]), np.array([.75, .70, .50]))
        self.assertAlmostEqual(row['r_p'], 1 / 3)
        self.assertAlmostEqual(row['g_p'], .15)
        self.assertAlmostEqual(row['g_f'], .10)
        self.assertAlmostEqual(row['delta_iou_oracle'], .05)
        self.assertEqual(row['n_up_0_7'], 1)
        self.assertEqual(row['n_down_0_7'], 0)

    def test_empty_mechanism_slice_uses_none(self):
        row = mechanism_row(np.array([]), np.array([]))
        self.assertIsNone(row['r_p'])
        self.assertIsNone(row['delta_iou_oracle'])

    def test_slice_names_are_frozen(self):
        slices = slice_sufficient(np.array([.5]), np.array([.6]), np.array([1]), np.array([35.]))
        self.assertEqual(list(slices), ['All', 'Easy', 'Moderate', 'Hard', '0-15m', '15-30m', '30-45m', '45m+'])
        self.assertEqual(slices['Moderate']['count'], 1)
        self.assertEqual(slices['30-45m']['count'], 1)

    def test_matching_summary_counts_unique_gt(self):
        summary = matching_summary(10, 4, 3, np.array([0, 0, 2, -1]))
        self.assertEqual(summary['matched_unique_gt_count'], 2)
        self.assertAlmostEqual(summary['matched_proposal_ratio'], .4)

    def test_decision_branches(self):
        self.assertEqual(decide_v6q(.10, .005)['outcome'], 'no_go')
        self.assertEqual(decide_v6q(.10, .020)['outcome'], 'discordant_repeat_second_seed')
        self.assertEqual(decide_v6q(.30, .005)['outcome'], 'weak_go_component_oracle')
        self.assertEqual(decide_v6q(.60, .005)['outcome'], 'strong_go_full_v6_candidate')

    def test_equivalence_requires_strictly_less_than_0001(self):
        validate_equivalence(metrics(), metrics(moderate=88.0009))
        with self.assertRaisesRegex(ValueError, 'equivalence'):
            validate_equivalence(metrics(), metrics(moderate=88.001))

    def test_detection_row_order_and_delta(self):
        rows = detection_rows(metrics(), metrics(), metrics(moderate=87.0), metrics(moderate=88.5))
        self.assertEqual(tuple(row['method'] for row in rows), DETECTION_ROW_ORDER)
        self.assertAlmostEqual(rows[-1]['3d_moderate'], .5)

    def test_missing_metric_is_rejected(self):
        incomplete = metrics()
        incomplete.pop('Car_bev/moderate_R40')
        with self.assertRaises(KeyError):
            detection_rows(incomplete, metrics(), metrics(), metrics())

    def test_runner_arguments_are_frozen(self):
        valid = SimpleNamespace(batch_size=1, workers=0, max_samples=3, match_iou=.6)
        validate_args(valid)
        with self.assertRaisesRegex(ValueError, 'batch_size'):
            validate_args(SimpleNamespace(batch_size=2, workers=0, max_samples=3, match_iou=.6))
        with self.assertRaisesRegex(ValueError, 'workers'):
            validate_args(SimpleNamespace(batch_size=1, workers=1, max_samples=3, match_iou=.6))
        with self.assertRaisesRegex(ValueError, 'freezes'):
            validate_args(SimpleNamespace(batch_size=1, workers=0, max_samples=3, match_iou=.5))

    def test_variant_batch_does_not_mutate_source(self):
        source = {'batch_box_preds': 'old-boxes', 'batch_cls_preds': 'old-scores', 'keep': 3}
        variant = variant_batch(source, 'new-boxes', 'new-scores')
        self.assertEqual(source['batch_box_preds'], 'old-boxes')
        self.assertEqual(variant['batch_box_preds'], 'new-boxes')
        self.assertEqual(variant['keep'], 3)

    def test_paired_iou_vectors_leave_unmatched_at_zero(self):
        matrix_f = np.array([[.1, .2], [.3, .4], [.5, .6]])
        matrix_p = matrix_f + .1
        iou_f, iou_p = paired_iou_vectors(matrix_f, matrix_p, np.array([1, -1, 0]))
        np.testing.assert_allclose(iou_f, [.2, 0., .5])
        np.testing.assert_allclose(iou_p, [.3, 0., .6])

    def test_filtered_info_gt_aligns_non_dontcare_boxes_before_class_filter(self):
        annos = {
            'name': np.array(['Car', 'Pedestrian', 'DontCare']),
            'difficulty': np.array([1, 2, -1]),
            'index': np.array([0, 1, -1]),
            'gt_boxes_lidar': np.array([[1., 0, 0, 1, 1, 1, 0], [2., 0, 0, 1, 1, 1, 0]]),
        }
        boxes, difficulty = filtered_info_gt(annos, ['Car'])
        self.assertEqual(boxes.shape, (1, 7))
        self.assertEqual(boxes[0, 0], 1.)
        np.testing.assert_array_equal(difficulty, [1])


if __name__ == '__main__':
    unittest.main()
