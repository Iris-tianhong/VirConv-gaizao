"""Diagnose visibility, vehicle neighborhood, and camera pose in two-view tail ranking."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

from .analyze_local_depth_residual import FRACTION, THRESHOLD_M, evaluate_group, frame_rows, write_csv
from .analyze_two_views import (RADIUS, SIDE_CENTER, camera_geometry, load_cloud, look_rotation,
                                render_view, score_queries)
from .export_g1a import SHAPE, save_npz, write_json
from .metrics import RANGES
from .run_local_depth_residual import neighbor_offsets


SCORES = ("A", "B", "C", "D", "original_global", "original_car")
SHIFT = np.array([1.0, 0.0, 0.0])
BOX_MARGIN_M = 0.3
BINS = (("all", 0, np.inf),) + RANGES


def car_boxes(path, offset):
    for row, line in enumerate(path.read_text().splitlines()):
        fields = line.split()
        if not fields or fields[0] != "Car":
            continue
        h, w, length, x, y, z, yaw = map(float, fields[8:15])
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        yield row + 1, np.array([x, y, z]) + offset, rotation, np.array([length / 2, h, w / 2])


def box_contains(points, center, rotation, half_size, margin=0.0):
    local = np.einsum("ij,jk->ik", points - center, rotation)
    lower = -half_size - margin
    upper = np.array([half_size[0], 0.0, half_size[2]]) + margin
    return ((local >= lower) & (local <= upper)).all(axis=1)


def box_evidence(cloud, rows, intrinsics, offset, labels):
    """Label anchors in 3D; assign query vehicles by their cached original 2D ROIs."""
    instances = np.zeros(len(cloud), dtype=np.int32)
    supported_gt = np.zeros(len(rows["u"]), dtype=bool)
    region = np.full(len(rows["u"]), "outside", dtype="U8")
    target = rows["object_id"] + 1
    pixels = np.column_stack((rows["u"], rows["v"]))
    ray = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(intrinsics).T
    reference = ray * (rows["d_gt"] + offset[2])[:, None]
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 0) for z in (-1, 1)])
    window = RADIUS * corners[corners[:, 1] == 0][:, [0, 2]]
    for instance, center, rotation, size in car_boxes(labels, offset):
        inside = box_contains(cloud, center, rotation, size)
        instances[inside] = np.where(instances[inside] == 0, instance, -1)
        query = target == instance
        supported_gt[query] = box_contains(reference[query], center, rotation, size, BOX_MARGIN_M)
        vertices = (corners * size) @ rotation.T + center
        if not query.any() or np.any(vertices[:, 2] <= 0):
            continue
        projected = vertices @ intrinsics.T
        hull = Delaunay(projected[:, :2] / projected[:, 2, None])
        uv = pixels[query]
        center_inside = hull.find_simplex(uv) >= 0
        window_inside = (hull.find_simplex(uv[:, None, :] + window) >= 0).all(axis=1)
        region[query] = np.where(center_inside, np.where(window_inside, "interior", "edge"), "outside")
    return instances, target, supported_gt, region


def available_mean(first, second):
    count = np.isfinite(first).astype(int) + np.isfinite(second)
    return (np.nan_to_num(first) + np.nan_to_num(second)) / np.where(count, count, np.nan)


def score_frame(source, cache, frame, config, calib, labels):
    dx, dy = neighbor_offsets(config["window_size"] // 2)
    mask_dir = Path(config["car_mask_dir"]) if config["car_mask_dir"] else None
    rows = frame_rows(source, cache, frame, dx, dy, config["min_support"], mask_dir)
    intrinsics, camera, offset = camera_geometry(calib)
    camera[:, 3] += offset
    cloud = load_cloud(cache / "virtual_points" / (frame + ".npz"), camera)
    query = rows["point_id"]
    if np.any((query < 0) | (query >= len(cloud))) or not np.allclose(
            cloud[query, 2], rows["d_pred"], atol=0.02, rtol=0.001):
        raise ValueError(frame + ": query IDs or depths do not match the original cloud")
    instances, targets, rows["gt_in_car_box"], rows["box_region"] = box_evidence(cloud, rows, intrinsics, offset, labels)
    oblique = np.array(SIDE_CENTER)
    poses = (("original", np.zeros(3), np.eye(3)), ("oblique", oblique, look_rotation(oblique)),
             ("translation", SHIFT, np.eye(3)))
    for name, center, rotation in poses:
        render = render_view(cloud, intrinsics, center, rotation, SHAPE)
        coords, visible, raw, count = score_queries(render, query, return_counts=True)
        _, _, car, car_count = score_queries(render, query, instances, targets, return_counts=True)
        rows[name + "_in_view"] = coords[:, 0] >= 0
        rows[name + "_visible"] = visible
        rows[name + "_raw"] = raw
        rows[name + "_strict"] = np.where(visible, raw, np.nan)
        rows[name + "_car"] = np.where(visible, car, np.nan)
        rows[name + "_count"], rows[name + "_car_count"] = count, car_count
    rows["A"] = (rows["original_raw"] + rows["oblique_raw"]) / 2
    rows["B"] = (rows["original_strict"] + rows["oblique_strict"]) / 2
    rows["C"] = (rows["original_car"] + rows["oblique_car"]) / 2
    rows["D"] = (rows["original_car"] + rows["translation_car"]) / 2
    rows["B_available"] = available_mean(rows["original_strict"], rows["oblique_strict"])
    rows["original_global"] = rows["original_strict"]
    return rows


def rank_metrics(rows, scores):
    metrics = []
    distance = rows["distance"]
    for name, low, high in BINS:
        inside = (distance >= low) & (distance < high)
        selected = {key: rows[key][inside] for key in ("signed_error",) + scores}
        selected["valid_fit"] = np.ones(int(inside.sum()), dtype=bool)
        results, _ = evaluate_group(selected, name, scores)
        metrics.extend(results)
    for name in scores:
        bins = [row for row in metrics if row["score"] == name and row["distance_bin"] != "all"
                and row["common_positive"]]
        total = sum(row["common_positive"] for row in bins)
        metrics_by_score = next(row for row in metrics if row["score"] == name and row["distance_bin"] == "all")
        metrics_by_score["stratified_top10_recall"] = (
            sum(row["top10_recall"] * row["common_positive"] for row in bins) / total if total else None)
    return metrics


def visibility_rows(rows, scope):
    for side in ("oblique", "translation"):
        common = rows["original_in_view"] & rows[side + "_in_view"]
        original, other = rows["original_visible"], rows[side + "_visible"]
        for name, mask in (("both_visible", common & original & other),
                           ("original_only", common & original & ~other),
                           ("second_only", common & ~original & other),
                           ("neither_visible", common & ~original & ~other),
                           ("outside_shared_view", ~common)):
            count = int(mask.sum())
            positive = int((mask & (rows["signed_error"] > THRESHOLD_M)).sum())
            yield dict(scope=scope, second_view=side, status=name, count=count, positive=positive,
                       positive_rate=positive / count if count else None)


def support_rows(rows):
    common = np.logical_and.reduce([np.isfinite(rows[name]) for name in SCORES])
    negatives = rows["signed_error"][common] <= THRESHOLD_M
    distance = rows["distance"][common]
    for method, second in (("C", "oblique"), ("D", "translation")):
        values = rows[method][common]
        support = np.minimum(rows["original_car_count"], rows[second + "_car_count"])[common]
        selected = np.zeros(len(values), dtype=float)
        for _, low, high in RANGES:
            band = (distance >= low) & (distance < high)
            scores = values[band]
            if not len(scores):
                continue
            budget = FRACTION * len(scores)
            index = len(scores) - int(np.ceil(budget))
            cutoff = np.partition(scores, index)[index]
            above, tied = scores > cutoff, scores == cutoff
            selected[band] = above + tied * ((budget - above.sum()) / tied.sum())
        for lower, upper in ((6, 12), (12, 24), (24, 49)):
            negative = negatives & (support >= lower) & (support < upper)
            count = int(negative.sum())
            false_positives = float(selected[negative].sum())
            yield dict(score=method, min_neighbors_from=lower, min_neighbors_to=upper-1,
                       negatives=count, expected_false_positives=false_positives,
                       false_positive_rate=false_positives / count if count else None)


def paired_bootstrap(rows, scores, frames, pairs, repeats):
    common = np.logical_and.reduce([np.isfinite(rows[key]) for key in scores])
    fields = {key: rows[key][common] for key in ("distance", "signed_error", "frame_id") + scores}
    by_frame = [np.flatnonzero(fields["frame_id"] == frame) for frame in frames]
    rng = np.random.RandomState(1024)
    deltas = {(first, second, metric): [] for first, second in pairs for metric in ("auprc", "stratified_top10_recall")}
    for _ in range(repeats):
        sampled = np.concatenate([by_frame[index] for index in rng.randint(len(frames), size=len(frames))])
        metric_rows = rank_metrics({key: value[sampled] for key, value in fields.items()}, scores)
        overall = {row["score"]: row for row in metric_rows if row["distance_bin"] == "all"}
        for (first, second, metric), values in deltas.items():
            a, b = overall[first][metric], overall[second][metric]
            if a is not None and b is not None:
                values.append(b - a)
    return [dict(baseline=first, score=second, metric=metric, valid_replicates=len(values),
                 ci95=np.percentile(values, [2.5, 97.5]).tolist() if values else None)
            for (first, second, metric), values in deltas.items()]


def run(source, kitti, output, repeats):
    source, output = source.resolve(), output.resolve()
    config = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    frames = config["frame_ids"]
    if config["status"] != "COMPLETE" or not frames or len(set(frames)) != len(frames) or repeats < 0:
        raise ValueError("a completed export and nonnegative bootstrap count are required")
    cache = Path(config["input_dir"]).resolve()
    if any(root == output or root in output.parents for root in (source, cache)):
        raise ValueError("use a new output directory outside the input caches")
    parts = [score_frame(source, cache, frame, config, kitti / "calib" / (frame + ".txt"),
                         kitti / "label_2" / (frame + ".txt")) for frame in frames]
    rows = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    in_car = rows["gt_in_car_box"]
    scopes = {"car_2d_roi": np.ones(len(in_car), dtype=bool), "gt_in_car_box": in_car,
              "box_interior": in_car & (rows["box_region"] == "interior"),
              "box_edge": in_car & (rows["box_region"] == "edge")}
    modes = {"strict_common": SCORES, "visibility_available": ("A", "B_available")}
    metrics, coverage, visibility, intervals = [], [], [], []
    for scope, mask in scopes.items():
        subset = {key: values[mask] for key, values in rows.items()}
        visibility.extend(visibility_rows(subset, scope))
        positive = subset["signed_error"] > THRESHOLD_M
        for mode, scores in modes.items():
            metrics.extend(dict(row, scope=scope, comparison=mode) for row in rank_metrics(subset, scores))
        for name in SCORES + ("B_available",):
            valid = np.isfinite(subset[name])
            coverage.append(dict(scope=scope, score=name, labelled=len(valid), available=int(valid.sum()),
                                 available_positive=int((positive & valid).sum()),
                                 coverage=float(valid.mean()) if len(valid) else None))
        if scope in ("car_2d_roi", "gt_in_car_box") and repeats:
            for mode, pairs in (("strict_common", (("B", "C"), ("C", "D"), ("original_car", "C"), ("original_car", "D"))),
                                ("visibility_available", (("A", "B_available"),))):
                intervals.extend(dict(row, scope=scope, comparison=mode) for row in
                                 paired_bootstrap(subset, modes[mode], frames, pairs, repeats))

    output.mkdir(parents=True, exist_ok=False)
    save_npz(output / "points.npz", rows)
    write_csv(output / "metrics.csv", list(metrics[0]), metrics)
    write_csv(output / "coverage.csv", list(coverage[0]), coverage)
    write_csv(output / "visibility.csv", list(visibility[0]), visibility)
    support = list(support_rows({key: value[in_car] for key, value in rows.items()}))
    write_csv(output / "support.csv", list(support[0]), support)
    write_json(output / "summary.json", {"status": "COMPLETE", "frame_ids": frames, "input_dir": str(source),
               "bootstrap_repeats": repeats, "box_reference_margin_m": BOX_MARGIN_M,
               "oblique_center_m": list(SIDE_CENTER), "translation_center_m": SHIFT.tolist(),
               "bootstrap_ci95": intervals, "metrics": metrics, "coverage": coverage, "visibility": visibility,
               "support_false_positives": support})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--kitti-training-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()
    run(args.input_dir, args.kitti_training_dir, args.output_dir, args.bootstrap)
