"""Scientific invariants and a CPU-only end-to-end report regression."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .analyze_g1a import run as analyze
from .export_g1a import (build_rows, digest, load_sampling, save_npz,
                         select_detector, validate_checkpoint_keys, write_json)
from .metrics import (REMOVAL, SIGNALS, RANGES, RankedCurve, area,
                      binary_metrics, bootstrap, evaluate, risk_lift)


class FakeCalibration:
    def img_to_rect(self, u, v, z):
        return np.column_stack([u, v, z])

    def rect_to_lidar(self, xyz):
        return np.asarray(xyz)

    def lidar_to_img(self, xyz):
        return np.asarray(xyz)[:, :2], np.asarray(xyz)[:, 2]


class MetricTests(unittest.TestCase):
    def test_training_checkpoint_extras_are_allowed_and_audited(self):
        extras = [module + "." + suffix for module in ("dimhalf_s2", "att_12")
                  for suffix in ("0.weight", "1.weight", "1.bias", "1.running_mean",
                                 "1.running_var", "1.num_batches_tracked")]
        audit = validate_checkpoint_keys(["encoder3", "encoder5", "encoder7"], extras,
                                         {"backbone.weight", "encoder3"})
        self.assertEqual(audit["ignored_training_keys"], sorted(extras))
        self.assertEqual(len(audit["ignored_training_keys"]), 12)

    def test_checkpoint_mismatch_still_fails_closed(self):
        for missing, unexpected in ((["backbone.weight"], []),
                                    (["backbone.running_mean"], []),
                                    ([], ["unknown.weight"]),
                                    ([], ["att_12.unknown.weight"])):
            with self.assertRaises(ValueError):
                validate_checkpoint_keys(missing, unexpected, {"backbone.weight"})

    def test_oracle_and_constant_ties(self):
        error = np.array([1., 4., 2., 9.])
        oracle = RankedCurve(error, error).curve()
        self.assertAlmostEqual(area(oracle, oracle), 0)
        constant = RankedCurve(error, np.ones(4)).curve()
        np.testing.assert_allclose(constant, error.mean())
        self.assertAlmostEqual(risk_lift(error, np.ones(4)), 1.)
        result = evaluate(error, {"constant": np.ones(4)})
        np.testing.assert_allclose([b["mae"] for b in result["signals"]["constant"]["error_percentile_bins"]], error.mean())
        for perm in ([3, 2, 1, 0], [1, 0, 3, 2]):
            np.testing.assert_allclose(RankedCurve(error[perm], np.ones(4)).curve(), constant)

    def test_endpoint_and_exact_retention(self):
        error = np.array([1., 3., 5., 7.])
        curve = RankedCurve(error, error).curve(removal=np.array([0., .25, .5, .75, 1.]))
        np.testing.assert_allclose(curve, [4., 3., 2., 1., 1.])
        perfect = evaluate(error, {"perfect": error})
        self.assertEqual(perfect["signals"]["perfect"]["ause"], 0.)

    def test_weighted_curves_equal_explicit_duplicate_frames(self):
        error = np.array([1., 4., 7., 2., 9.])
        score = np.array([0., 0., 1., 1., 2.])
        cluster = np.array([0, 0, 1, 1, 2])
        for counts in ([2, 1, 0], [0, 0, 3], [1, 1, 1]):
            ids = np.repeat(np.arange(5), np.asarray(counts)[cluster])
            actual = RankedCurve(error, score, cluster).curve(counts)
            expected = RankedCurve(error[ids], score[ids]).curve()
            np.testing.assert_allclose(actual, expected)

    def test_bootstrap_is_paired_pooled_not_mean_frame_ause(self):
        error = np.array([1., 4., 7., 2., 9.])
        distance = np.array([3., 2., 0., 1., 4.])
        score = np.array([0., 0., 1., 1., 2.])
        cluster = np.array([0, 0, 1, 1, 2])
        result = bootstrap(error, {"distance": distance, "test": score}, cluster, 3, 20, 7)
        rng = np.random.RandomState(7)
        expected = []
        for _ in range(20):
            counts = np.bincount(rng.randint(3, size=3), minlength=3)
            ids = np.repeat(np.arange(5), counts[cluster])
            report = evaluate(error[ids], {"distance": distance[ids], "test": score[ids]})
            expected.append(report["signals"]["test"]["ause"]-report["signals"]["distance"]["ause"])
        np.testing.assert_allclose(result["draws"]["test"], expected)

    def test_binary_metrics_ties_and_degenerate_labels(self):
        result = binary_metrics(np.array([0., 4., 0., 4.]), np.ones(4), 2.)
        self.assertAlmostEqual(result["auroc"], .5)
        self.assertAlmostEqual(result["auprc"], .5)
        self.assertIsNone(binary_metrics(np.ones(4), np.arange(4), 2.)["auprc"])
        perfect = binary_metrics(np.array([0., 0., 4., 4.]), np.arange(4), 2.)
        self.assertEqual(perfect["auroc"], 1.)
        self.assertEqual(perfect["auprc"], 1.)

    def test_missing_labels_do_not_create_independent_clusters(self):
        result = bootstrap(np.array([1., 4.]), {"distance": np.array([1., 2.]),
                             "test": np.array([2., 1.])}, np.array([0, 0]), 100, 20)
        self.assertEqual(result["status"], "INSUFFICIENT")
        self.assertEqual(result["num_clusters_with_gt"], 1)

    def test_original_sampler_reproducible_and_preserves_rng(self):
        rng = np.random.RandomState(19)
        xyz = np.column_stack([rng.uniform(0, 70, 1000), np.zeros(1000), np.zeros(1000)])
        points = np.column_stack([xyz, np.zeros((1000, 5))])
        # Calibration fake has depth=0, matching repository FOV >=0.
        np.random.seed(44)
        state = np.random.get_state()
        selected = select_detector(points, FakeCalibration(), (352, 1216), 9, .8, [0, -40, -3, 70.4, 40, 1])
        after = np.random.get_state()
        np.testing.assert_array_equal(state[1], after[1])
        np.random.seed(9)
        ids = np.arange(len(points))
        expected = load_sampling().input_point_discard(np.column_stack([xyz, ids]), bin_num=10, rate=.8)
        np.testing.assert_array_equal(np.flatnonzero(selected), np.sort(expected[:, -1].astype(int)))
        np.testing.assert_array_equal(selected, select_detector(points, FakeCalibration(), (352, 1216), 9, .8, [0, -40, -3, 70.4, 40, 1]))

    def test_export_rows_do_not_score_input_gt_and_keep_unlabelled_source(self):
        shape = (352, 1216)
        pred = np.full(shape, 10., dtype=np.float32)
        maps = {name: pred.copy() for name in ("d_pred", "d_rgb", "d_depth", "rgb_fusion_weight", "depth_fusion_weight", "fusion_entropy")}
        gt = np.zeros(shape, np.float32)
        gt[0, 0], gt[0, 1] = 9., 8.
        support = np.zeros(shape, np.float32)
        support[0, 0] = 9.
        points = np.array([[0, 0, 10], [1, 0, 10], [2, 0, 10]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as temporary:
            labels = Path(temporary) / "labels.txt"
            labels.write_text("Car 0 0 0 0 0 1 1 1 1 1 0 0 0 0\n")
            rows, counts = build_rows("000001", maps, gt, support, points, np.ones(3, bool), FakeCalibration(), labels)
        self.assertEqual(counts["all_evaluable_pixels"], 1)
        self.assertEqual(counts["detector_vp_with_gt"], 1)
        np.testing.assert_array_equal(rows["valid_gt"], [True, False, True, False])
        self.assertTrue(np.isnan(rows["d_gt"][-1]))
        self.assertFalse(rows["is_foreground"].any())

    def test_cpu_end_to_end_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frames = ["000001", "000002", "000003"]
            config = {"frame_ids": frames, "mode": "independent", "smoke_only": False,
                      "foreground_dir": None, "gt_manifest": {f: {"sequence": f} for f in frames}}
            write_json(root / "export_config.json", config)
            write_json(root / "export_summary.json", {"status": "COMPLETE", "num_frames": 3})
            for i, frame in enumerate(frames):
                n = 24
                error = np.linspace(0, 5, n).astype(np.float32)
                rows = {"population": np.ones(n, np.uint8), "is_foreground": np.zeros(n, bool),
                        "is_detector_vp": np.ones(n, bool), "object_id": np.zeros(n, int),
                        "object_class": np.full(n, "Car", dtype="U12"), "valid_gt": np.ones(n, bool),
                        "is_input_observed": np.zeros(n, bool), "abs_error": error,
                        "distance": np.linspace(1, 75, n).astype(np.float32), "fusion_entropy": error,
                        "branch_disagreement": error, "nearest_lidar_pixel_dist": error}
                path = root / "virtual_points" / (frame+".npz")
                save_npz(path, rows)
                ranges = {name: {"total": int(((rows["distance"] >= lo) & (rows["distance"] < hi)).sum()),
                                  "with_gt": int(((rows["distance"] >= lo) & (rows["distance"] < hi)).sum())} for name, lo, hi in RANGES}
                write_json(root / "frames" / (frame+".json"), {"rows_sha256": digest(path), "detector_vp": n,
                           "detector_vp_with_gt": n, "coverage_by_range": ranges, "gt_pixels_input_excluded": 0})
            analyze(argparse.Namespace(input_dir=root, output_dir=root / "analysis", bootstrap=20,
                                       bootstrap_unit="frame", seed=7))
            summary = json.loads((root / "analysis" / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["num_detector_vp_with_gt"], 72)
            self.assertEqual(summary["decision"], "EXPLORATORY_WEAK_GO")
            self.assertEqual(len(summary["bootstrap"]["comparisons"]), 3)
            self.assertTrue((root / "analysis" / "report.md").is_file())
            self.assertEqual(len(list((root / "analysis" / "figures").glob("*.png"))), 5)
            self.assertEqual(len((root / "analysis" / "per_frame_metrics.csv").read_text().splitlines()), 4)


if __name__ == "__main__":
    unittest.main()
