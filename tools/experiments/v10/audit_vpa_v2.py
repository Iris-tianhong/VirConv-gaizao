"""Audit VPA-V2 selection, neighbor-count controls and additional view information."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .analyze_local_depth_residual import THRESHOLD_M, write_csv
from .analyze_two_views import MIN_NEIGHBORS, camera_geometry
from .analyze_vpa_v2 import BINS, SCORES, box_contains, car_boxes, paired_bootstrap, rank_metrics
from .export_g1a import write_json
from .metrics import binary_metrics
from .run_local_depth_residual import neighbor_offsets


COUNT_BINS = ((6, 49), (6, 12), (12, 18), (18, 24), (24, 49))
POSES = ("original", "oblique", "translation")


def attrition(rows, positive, common):
    remaining = positive.copy()
    counts = [dict(stage="labelled_car_2d_roi", remaining=int(remaining.sum()), excluded=None)]
    stages = [("gt_in_car_box", rows["gt_in_car_box"])]
    for pose in POSES:
        stages.extend(((pose + "_in_view", rows[pose + "_in_view"]),
                       (pose + "_visible", rows[pose + "_visible"]),
                       (pose + "_global_support", rows[pose + "_count"] >= MIN_NEIGHBORS)))
    stages.extend((pose + "_car_support", rows[pose + "_car_count"] >= MIN_NEIGHBORS) for pose in POSES)
    independent = {}
    for stage, valid in stages:
        excluded = int((remaining & ~valid).sum())
        remaining &= valid
        counts.append(dict(stage=stage, remaining=int(remaining.sum()), excluded=excluded))
        if stage != "gt_in_car_box":
            independent[stage] = int((positive & rows["gt_in_car_box"] & ~valid).sum())
    assert np.array_equal(remaining, positive & common & rows["gt_in_car_box"])
    return counts, independent


def lidar_agreement(rows, cache, kitti, frames):
    """Check same-box input LiDAR near the labelled ray as an additional agreement proxy."""
    agrees = np.zeros(len(rows["u"]), dtype=bool)
    dx, dy = neighbor_offsets(5)
    for frame in frames:
        indices = np.flatnonzero((rows["frame_id"] == frame) & rows["gt_in_car_box"])
        if not len(indices):
            continue
        intrinsics, _, offset = camera_geometry(kitti / "calib" / (frame + ".txt"))
        inverse = np.linalg.inv(intrinsics)
        with np.load(str(cache / "maps" / (frame + ".npz")), allow_pickle=False) as maps:
            sparse = maps["input_sparse_depth"]
        for instance, center, rotation, size in car_boxes(kitti / "label_2" / (frame + ".txt"), offset):
            query = indices[rows["object_id"][indices] + 1 == instance]
            if not len(query):
                continue
            u, v, gt = (rows[key][query] for key in ("u", "v", "d_gt"))
            reference = (np.column_stack((u, v, np.ones(len(u)))) @ inverse.T) * (gt + offset[2])[:, None]
            x, y = u[:, None] + dx, v[:, None] + dy
            height, width = sparse.shape
            in_view = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            depth = sparse[y.clip(0, height - 1), x.clip(0, width - 1)]
            near = in_view & (depth > 0) & (np.abs(depth - gt[:, None]) <= 0.30)
            point = np.column_stack((x[near], y[near], np.ones(int(near.sum())))) @ inverse.T
            point *= (depth[near] + offset[2])[:, None]
            consistent = np.zeros_like(near)
            consistent[near] = box_contains(point, center, rotation, size)
            agrees[query] = box_contains(reference, center, rotation, size) & (consistent.sum(axis=1) >= 2)
    return agrees


def fit_scores(features, positive, fold):
    """Fixed L2 logistic model, with normalization fitted on training frames only."""
    scores = np.empty(len(positive))
    for i in np.unique(fold):
        train = fold != i
        x, y = features[train], positive[train].astype(float)
        if not y.any() or y.all():
            raise ValueError("each training fold needs both classes")
        mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
        x = np.column_stack((np.ones(len(x)), (x - mean) / scale))

        def objective(weights):
            logit = x @ weights
            penalized = np.r_[0.0, weights[1:]]
            probability = np.exp(-np.logaddexp(0., -logit))
            return (np.logaddexp(0., logit).sum() - y @ logit + 0.5 * (penalized @ penalized),
                    x.T @ (probability - y) + penalized)

        fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(fit.message)
        scores[~train] = fit.x[0] + ((features[~train] - mean) / scale) @ fit.x[1:]
    return scores


def compare_counts(rows, seed=1024):
    error = rows["signed_error"]
    positive = error > THRESHOLD_M
    n1, n2 = rows["original_car_count"], rows["oblique_car_count"]
    count = np.minimum(n1, n2)
    original = rows["original_car"]
    delta = rows["oblique_car"] - original
    rng = np.random.RandomState(seed)
    frames = rng.permutation(np.unique(rows["frame_id"]))
    frame_folds = {frame: i % 5 for i, frame in enumerate(frames)}
    fold = np.array([frame_folds[frame] for frame in rows["frame_id"]])
    controls = np.column_stack((original, n1, n2, rows["distance"]))
    scores = {"C1_fewer_neighbors": -count, "C2_car_fraction": rows["C"],
              "fraction_only_oof": fit_scores(rows["C"][:, None], positive, fold),
              "C3_fraction_and_count_oof": fit_scores(np.column_stack((rows["C"], count)), positive, fold),
              "view_delta_only": delta, "original_count_distance_oof": fit_scores(controls, positive, fold),
              "original_count_distance_plus_delta_oof": fit_scores(np.column_stack((controls, delta)), positive, fold)}
    results = []
    for lower, upper in COUNT_BINS:
        selected = (count >= lower) & (count < upper)
        for name, values in scores.items():
            n = int(selected.sum())
            ap = binary_metrics(error[selected], values[selected], THRESHOLD_M)["auprc"] if n else None
            results.append(dict(min_neighbors_from=lower, min_neighbors_to=upper-1, score=name, count=n,
                                positive=int((selected & positive).sum()), auprc=ap))
    delta_rows = []
    for name, chosen in (("increased", delta > 0), ("unchanged", delta == 0), ("decreased", delta < 0)):
        n, positives = int(chosen.sum()), int((chosen & positive).sum())
        delta_rows.append(dict(change=name, count=n, positive=positives, positive_rate=positives/n if n else None))

    # Exact distribution of the nearer count after drawing the same number of global neighbors.
    raw_n1, raw_n2 = rows["original_count"], rows["oblique_count"]
    raw_near1 = np.rint(raw_n1 * rows["original_raw"]).astype(int)
    raw_near2 = np.rint(raw_n2 * rows["oblique_raw"]).astype(int)
    random_ap = []
    for _ in range(256):
        sampled1 = rng.hypergeometric(raw_near1, raw_n1 - raw_near1, n1) / n1
        sampled2 = rng.hypergeometric(raw_near2, raw_n2 - raw_near2, n2) / n2
        random_ap.append(binary_metrics(error, (sampled1 + sampled2) / 2, THRESHOLD_M)["auprc"])
    random_control = dict(repeats=len(random_ap), mean_auprc=float(np.mean(random_ap)),
                          empirical_interval_95=np.percentile(random_ap, [2.5, 97.5]).tolist())
    distributions = {name: dict(count=len(count[mask]), median=float(np.median(count[mask])),
                                quartiles=np.percentile(count[mask], [25, 75]).tolist(),
                                delta_mean=float(delta[mask].mean()), delta_median=float(np.median(delta[mask])))
                     for name, mask in (("positive", positive), ("negative", ~positive))}
    return results, delta_rows, random_control, distributions, scores


def run(source, kitti, output):
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents:
        raise ValueError("use a new output directory outside the VPA-V2 results")
    previous = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((Path(previous["input_dir"]) / "summary.json").read_text(encoding="utf-8"))
    with np.load(str(source / "points.npz"), allow_pickle=False) as saved:
        rows = {key: saved[key] for key in saved.files}
    positive = rows["signed_error"] > THRESHOLD_M
    common = np.logical_and.reduce([np.isfinite(rows[key]) for key in SCORES])
    in_car = rows["gt_in_car_box"]
    flow, overlap = attrition(rows, positive, common)
    breakdown = []
    for group, low, high in BINS:
        distance = (rows["distance"] >= low) & (rows["distance"] < high)
        for region in ("all", "interior", "edge", "outside"):
            select = in_car & positive & distance
            if region != "all":
                select &= rows["box_region"] == region
            kept = int((select & common).sum())
            breakdown.append(dict(distance_bin=group, box_region=region, positive=int(select.sum()),
                                  kept=kept, lost=int(select.sum()) - kept))
    chosen = common & in_car
    selected = {key: value[chosen] for key, value in rows.items()}
    counts, delta, random_control, distributions, scores = compare_counts(selected)
    controlled = ("original_count_distance_oof", "original_count_distance_plus_delta_oof")
    delta_intervals = paired_bootstrap(dict(selected, **scores), controlled, previous["frame_ids"], (controlled,), 500)
    agrees = lidar_agreement(rows, Path(config["input_dir"]), kitti, previous["frame_ids"])
    quality = []
    for name, subset in (("same_box_lidar_agrees", in_car & agrees), ("other_box_reference", in_car & ~agrees)):
        quality.extend(dict(row, scope=name) for row in rank_metrics({key: value[subset] for key, value in rows.items()}, SCORES))

    output.mkdir(parents=True, exist_ok=False)
    for name, result in (("attrition", flow), ("positive_coverage", breakdown), ("neighbor_controls", counts),
                         ("view_delta", delta), ("reference_agreement", quality)):
        write_csv(output / (name + ".csv"), list(result[0]), result)
    write_json(output / "summary.json", {"status": "COMPLETE", "input_dir": str(source),
               "overlapping_failure_counts": overlap, "count_and_delta_distributions": distributions,
               "count_matched_random_control": random_control,
               "view_delta_oof_fixed_predictions_bootstrap": delta_intervals,
               "reference_lidar_agreement": {"radius_px": 5, "max_depth_gap_m": 0.30, "min_neighbors": 2},
               "gt_in_car_box_metrics": [row for row in previous["metrics"] if row["scope"] == "gt_in_car_box"],
               "gt_in_car_box_bootstrap": [row for row in previous["bootstrap_ci95"] if row["scope"] == "gt_in_car_box"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--kitti-training-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.input_dir, args.kitti_training_dir, args.output_dir)
