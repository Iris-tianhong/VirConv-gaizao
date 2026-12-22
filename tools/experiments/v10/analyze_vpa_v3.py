"""Compare a local inverse-depth surface with the frozen single-view car score."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .analyze_local_depth_residual import FRACTION, THRESHOLD_M, write_csv
from .analyze_two_views import MIN_NEIGHBORS, RADIUS, camera_geometry, load_cloud, render_view
from .analyze_vpa_v2 import BINS, box_evidence
from .audit_vpa_v2 import lidar_agreement
from .export_g1a import SHAPE, save_npz, write_json
from .metrics import RANGES, RankedCurve, binary_metrics
from .run_local_depth_residual import depth_windows, fit_reference_depth, neighbor_offsets


METHODS = ("A_same_car", "B_surface", "C_combined", "D_median", "E_random")
TRIM_M = 0.30
BUDGETS = np.linspace(0, 1, 21)


def score_surfaces(rows, cache, kitti, frames):
    surface = np.full(len(rows["u"]), np.nan)
    median = np.full(len(surface), np.nan)
    query_depth = np.full(len(surface), np.nan)
    dx, dy = neighbor_offsets(RADIUS)
    for frame in frames:
        indices = np.flatnonzero(rows["frame_id"] == frame)
        frame_rows = {key: rows[key][indices] for key in ("u", "v", "d_gt", "object_id")}
        intrinsics, camera, offset = camera_geometry(kitti / "calib" / (frame + ".txt"))
        camera[:, 3] += offset
        cloud = load_cloud(cache / "virtual_points" / (frame + ".npz"), camera)
        query = rows["point_id"][indices]
        if np.any((query < 0) | (query >= len(cloud))) or not np.allclose(
                cloud[query, 2], rows["d_pred"][indices], atol=0.02, rtol=0.001):
            raise ValueError(frame + ": virtual-point IDs or depths differ from VPA-V2")
        instances, target, associated, region = box_evidence(
            cloud, frame_rows, intrinsics, offset, kitti / "label_2" / (frame + ".txt"))
        if not np.array_equal(associated, rows["gt_in_car_box"][indices]) or not np.array_equal(
                region, rows["box_region"][indices]):
            raise ValueError(frame + ": evaluation car or region differs from VPA-V2")
        pixels, depth, point_map, depth_map = render_view(cloud, intrinsics, np.zeros(3), np.eye(3), SHAPE)
        instance_map = np.zeros_like(point_map)
        occupied = point_map >= 0
        instance_map[occupied] = instances[point_map[occupied]]
        valid = np.isfinite(rows["A_same_car"][indices])
        selected = indices[valid]
        if not len(selected):
            continue
        u, v = pixels[query[valid]].T
        if not np.array_equal(point_map[v, u], query[valid]):
            raise ValueError(frame + ": A candidates no longer have the same visibility")
        z, eligible, _ = depth_windows(depth_map, u, v, dx, dy, instance_map, center_instances=target[valid])
        if not np.array_equal(eligible.sum(axis=1), rows["original_car_count"][selected]):
            raise ValueError(frame + ": neighborhood support differs from VPA-V2")
        median[selected] = np.nanmedian(np.where(eligible, z, np.nan), axis=1)
        surface[selected], _, _ = fit_reference_depth(depth_map, u, v, RADIUS, MIN_NEIGHBORS, instance_map,
                                                      center_instances=target[valid], trim_m=TRIM_M)
        query_depth[selected] = depth[query[valid]]
    return surface, median, query_depth


def combine_ranks(a, b, distance):
    result = np.full(len(a), np.nan)
    for _, low, high in RANGES:
        band = (distance >= low) & (distance < high)
        base = band & np.isfinite(a)
        fitted = base & np.isfinite(b)
        if base.any():
            result[base] = rankdata(a[base]) / base.sum()
        if fitted.any():
            result[fitted] = (result[fitted] + rankdata(b[fitted]) / fitted.sum()) / 2
    return result


def budget_curve(error, score, fractions, random=False):
    """Expected inspected points and true tails at a budget defined over the entire input."""
    scored = np.isfinite(score)
    n = int(scored.sum())
    inspected = np.minimum(np.asarray(fractions) * len(error), n)
    if not n:
        return inspected, np.zeros_like(inspected)
    positive = (error[scored] > THRESHOLD_M).astype(float)
    if random:
        return inspected, inspected * positive.mean()
    curve = RankedCurve(positive, -score[scored])
    found = inspected * curve.curve(removal=1 - inspected / n)
    return inspected, found


def conditional_auprc(error, score, random):
    valid = np.isfinite(score)
    n = int(valid.sum())
    positives = int((error[valid] > THRESHOLD_M).sum())
    if positives == 0 or positives == n:
        return None
    if random:
        # Exact expected average precision under a uniform random permutation.
        harmonic = np.sum(1.0 / np.arange(1, n + 1))
        return float((harmonic + (positives - 1) * (n - harmonic) / (n - 1)) / n)
    return binary_metrics(error[valid], score[valid], THRESHOLD_M)["auprc"]


def evaluate(rows, scope, comparison, selected):
    distance, error = rows["distance"], rows["signed_error"]
    metrics, risk = [], []
    for method in METHODS:
        is_random = method == "E_random"
        total_inspected = np.zeros_like(BUDGETS)
        total_found = np.zeros_like(BUDGETS)
        for name, low, high in RANGES:
            mask = selected & (distance >= low) & (distance < high)
            inspected, found = budget_curve(error[mask], rows[method][mask], BUDGETS, is_random)
            total_inspected += inspected
            total_found += found
            metrics.append(metric_row(scope, comparison, name, method, error[mask], rows[method][mask], inspected, found))
        metrics.append(metric_row(scope, comparison, "all", method, error[selected], rows[method][selected],
                                  total_inspected, total_found))
        n, p = int(selected.sum()), int((selected & (error > THRESHOLD_M)).sum())
        for budget, inspected, found in zip(BUDGETS, total_inspected, total_found):
            remaining = n - inspected
            risk.append(dict(scope=scope, comparison=comparison, method=method, requested_budget=float(budget),
                             inspected_fraction=float(inspected/n) if n else None,
                             remaining_fraction=float(remaining/n) if n else None,
                             remaining_tail_rate=float(max(0, p-found)/remaining) if remaining > 1e-8 else None))
    return metrics, risk


def metric_row(scope, comparison, name, method, error, score, inspected, found):
    total, positive = len(error), error > THRESHOLD_M
    valid = np.isfinite(score)
    n, p = int(valid.sum()), int(positive.sum())
    found_positive = float(np.interp(FRACTION, BUDGETS, found))
    return dict(scope=scope, comparison=comparison, distance_bin=name, method=method,
                total=total, positive=p, scored=n, scored_positive=int((positive & valid).sum()),
                coverage=n/total if total else None, tail_coverage=float((positive & valid).sum()/p) if p else None,
                conditional_auprc=conditional_auprc(error, score, method == "E_random"),
                inspected_at_budget=float(np.interp(FRACTION, BUDGETS, inspected)), found_at_budget=found_positive,
                overall_recall_at_budget=found_positive/p if p else None)


def budget_difference(rows, mask, frames, method):
    scores = ("A_same_car", method)
    indices = [np.flatnonzero(mask & (rows["frame_id"] == frame)) for frame in frames]
    rng = np.random.RandomState(1024)
    differences = []
    for _ in range(500):
        sample = np.concatenate([indices[i] for i in rng.randint(len(frames), size=len(frames))])
        error, distance = rows["signed_error"][sample], rows["distance"][sample]
        positives = (error > THRESHOLD_M).sum()
        if not positives:
            continue
        found = np.zeros(2)
        for _, low, high in RANGES:
            band = (distance >= low) & (distance < high)
            for i, name in enumerate(scores):
                _, tails = budget_curve(error[band], rows[name][sample[band]], [FRACTION])
                found[i] += tails[0]
        differences.append(float((found[1] - found[0]) / positives))
    return dict(method=method, baseline=scores[0], valid_replicates=len(differences),
                ci95=np.percentile(differences, [2.5, 97.5]).tolist() if differences else None)


def run(source, kitti, output):
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents:
        raise ValueError("use a new output directory outside the VPA-V2 results")
    prior = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((Path(prior["input_dir"]) / "summary.json").read_text(encoding="utf-8"))
    frames = prior["frame_ids"]
    if prior["status"] != "COMPLETE" or frames != config["frame_ids"]:
        raise ValueError("completed VPA-V2 and its original frames are required")
    cache = Path(config["input_dir"])
    fields = ("frame_id", "point_id", "object_id", "u", "v", "d_pred", "d_gt", "distance", "signed_error",
              "original_car", "original_car_count", "gt_in_car_box", "box_region")
    with np.load(str(source / "points.npz"), allow_pickle=False) as saved:
        rows = {key: saved[key] for key in fields}
    rows["A_same_car"] = rows.pop("original_car")
    surface, median, z = score_surfaces(rows, cache, kitti, frames)
    rows["surface_depth"], rows["median_depth"] = surface, median
    rows["B_surface"] = np.abs(1.0/surface - 1.0/z)
    rows["D_median"] = np.abs(1.0/median - 1.0/z)
    rows["C_combined"] = combine_ranks(rows["A_same_car"], rows["B_surface"], rows["distance"])
    rows["E_random"] = np.zeros(len(z))  # Evaluated analytically, with every point eligible.
    agrees = lidar_agreement(rows, cache, kitti, frames)
    rows["lidar_agrees"] = agrees
    in_car = rows["gt_in_car_box"]
    scopes = {"car_2d_roi": np.ones(len(z), dtype=bool), "gt_in_car_box": in_car,
              "box_interior": in_car & (rows["box_region"] == "interior"),
              "box_edge": in_car & (rows["box_region"] == "edge"),
              "same_box_lidar_agrees": in_car & agrees, "other_box_reference": in_car & ~agrees}
    common = np.logical_and.reduce([np.isfinite(rows[method]) for method in METHODS])
    metrics, risk = [], []
    for scope, mask in scopes.items():
        for comparison, eligible in (("full_population", mask), ("common_scored", mask & common)):
            method_metrics, curve = evaluate(rows, scope, comparison, eligible)
            metrics.extend(method_metrics)
            risk.extend(curve)
    intervals = [budget_difference(rows, in_car, frames, method) for method in ("B_surface", "C_combined")]
    output.mkdir(parents=True, exist_ok=False)
    save_npz(output / "points.npz", rows)
    write_csv(output / "metrics.csv", list(metrics[0]), metrics)
    write_csv(output / "risk_coverage.csv", list(risk[0]), risk)
    write_json(output / "summary.json", {"status": "COMPLETE", "input_dir": str(source), "frame_ids": frames,
               "rear_tail_threshold_m": THRESHOLD_M, "surface_trim_m": TRIM_M,
               "min_surface_fraction": 0.6, "min_neighbors": MIN_NEIGHBORS, "fraction_per_distance_bin": FRACTION,
               "full_population_paired_frame_bootstrap_ci95": intervals, "metrics": metrics})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--kitti-training-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.input_dir, args.kitti_training_dir, args.output_dir)
