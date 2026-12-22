"""Test LiDAR-supported camera-ray residuals against a local depth median."""

import argparse
import json
from pathlib import Path

import numpy as np

from .analyze_local_depth_residual import THRESHOLD_M, evaluate_group, frame_rows, write_csv
from .export_g1a import save_npz, write_json
from .metrics import RANGES
from .run_local_depth_residual import depth_windows, neighbor_offsets


RADIUS = 9
MIN_ANCHORS = 6
LAYER_HALF_WIDTH_M = 1.0
MAX_PLANE_ERROR_M = 0.35
STATUS = ("scored", "too_few_anchors", "mixed_depth_layers", "outside_anchor_hull", "poor_plane_fit")


def lidar_reference(depth, u, v):
    """Interpolate a coherent LiDAR layer at the query pixel, without using GT or VP depth."""
    dx, dy = neighbor_offsets(RADIUS)
    angle = np.arctan2(dy, dx)
    order = np.argsort(angle)
    dx, dy, angle = dx[order], dy[order], angle[order]
    design = np.column_stack((np.ones(len(dx)), dx / RADIUS, dy / RADIUS))
    reference = np.full(len(u), np.nan, dtype=np.float32)
    status = np.full(len(u), 1, dtype=np.uint8)
    anchors = np.zeros(len(u), dtype=np.int16)
    for start in range(0, len(u), 1024):
        batch = slice(start, start + 1024)
        z, valid, _ = depth_windows(depth, u[batch], v[batch], dx, dy, None)
        counts = valid.sum(axis=1)
        for i in np.flatnonzero(counts >= MIN_ANCHORS):
            index = start + i
            center_depth = np.median(z[i, valid[i]])
            layer = valid[i] & (np.abs(z[i] - center_depth) <= LAYER_HALF_WIDTH_M)
            anchors[index] = layer.sum()
            if anchors[index] < MIN_ANCHORS or 3 * anchors[index] < 2 * counts[i]:
                status[index] = 2
                continue
            directions = angle[layer]
            if np.diff(np.r_[directions, directions[0] + 2 * np.pi]).max() >= np.pi - 1e-10:
                status[index] = 3
                continue
            plane = design[layer]
            depths = z[i, layer]
            coefficients, _, rank, _ = np.linalg.lstsq(plane, 1.0 / depths, rcond=None)
            predicted_rho = plane @ coefficients
            if (rank != 3 or coefficients[0] <= 0 or np.any(predicted_rho <= 0) or
                    np.max(np.abs(1.0 / predicted_rho - depths)) > MAX_PLANE_ERROR_M):
                status[index] = 4
                continue
            reference[index] = 1.0 / coefficients[0]
            status[index] = 0
    return reference, status, anchors


def evaluate(rows):
    metrics, coverage = [], []
    distance = rows["distance"]
    for group, low, high in (("all", 0, np.inf),) + RANGES:
        selected = (distance >= low) & (distance < high)
        scored = rows["lidar_status"] == 0
        labelled = selected & rows["valid_gt"]
        positive = np.zeros(len(distance), dtype=bool)
        positive[labelled] = rows["signed_error"][labelled] > THRESHOLD_M
        coverage.append(dict(distance_bin=group, total=int(selected.sum()), labelled=int(labelled.sum()),
                             positive=int(positive.sum()), supported=int((selected & scored).sum()),
                             supported_labelled=int((labelled & scored).sum()),
                             supported_positive=int((positive & scored).sum())))
        subset = {name: values[labelled] for name, values in rows.items()}
        # A valid local median is sufficient. The earlier plane is not part of this comparison.
        subset["valid_fit"] = np.isfinite(subset["median_residual_m"])
        for mode, scores in (("lidar_supported", ("median_residual_m", "lidar_residual_m")),
                             ("all_labelled", ("median_residual_m", "lidar_or_median_residual_m"))):
            results, _ = evaluate_group(subset, group, scores)
            metrics.extend(dict(row, population=mode) for row in results)
    return metrics, coverage


def run(source, output):
    source, output = source.resolve(), output.resolve()
    config = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    frames = config["frame_ids"]
    if config["status"] != "COMPLETE" or not frames or len(set(frames)) != len(frames):
        raise ValueError("a completed local depth residual export is required")
    cache = Path(config["input_dir"]).resolve()
    if any(root == output or root in output.parents for root in (source, cache)):
        raise ValueError("use a new output directory outside the input caches")
    dx, dy = neighbor_offsets(config["window_size"] // 2)
    mask_dir = Path(config["car_mask_dir"]) if config["car_mask_dir"] else None
    parts = []
    for frame in frames:
        rows = frame_rows(source, cache, frame, dx, dy, config["min_support"], mask_dir, include_unlabelled=True)
        with np.load(str(cache / "maps" / (frame + ".npz")), allow_pickle=False) as maps:
            sparse = maps["input_sparse_depth"]
        reference, status, anchors = lidar_reference(sparse, rows["u"].astype(np.int32), rows["v"].astype(np.int32))
        rows["lidar_reference_m"] = reference
        rows["lidar_status"] = status
        rows["lidar_anchor_count"] = anchors
        rows["lidar_residual_m"] = rows["d_pred"] - reference
        rows["lidar_or_median_residual_m"] = np.where(status == 0, rows["lidar_residual_m"], rows["median_residual_m"])
        parts.append(rows)
    rows = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    metrics, coverage = evaluate(rows)
    stratified = []
    for overall in (row for row in metrics if row["distance_bin"] == "all"):
        bins = [row for row in metrics if row["distance_bin"] != "all" and row["score"] == overall["score"]
                and row["population"] == overall["population"] and row["common_positive"]]
        positives = sum(row["common_positive"] for row in bins)
        recall = sum(row["top10_recall"] * row["common_positive"] for row in bins) / positives if positives else None
        stratified.append({"population": overall["population"], "score": overall["score"], "top10_recall": recall})
    output.mkdir(parents=True, exist_ok=False)
    save_npz(output / "points.npz", rows)
    write_csv(output / "metrics.csv", list(metrics[0]), metrics)
    write_csv(output / "coverage.csv", list(coverage[0]), coverage)
    write_json(output / "summary.json", {"status": "COMPLETE", "frame_ids": frames, "input_dir": str(source),
               "radius_px": RADIUS, "min_anchors": MIN_ANCHORS, "layer_half_width_m": LAYER_HALF_WIDTH_M,
               "max_plane_error_m": MAX_PLANE_ERROR_M, "coverage": coverage, "metrics": metrics,
               "top10_recall_by_distance_budget": stratified,
               "lidar_status_codes": list(STATUS),
               "lidar_status_counts": {name: int((rows["lidar_status"] == i).sum()) for i, name in enumerate(STATUS)}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="completed local residual export")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory outside the input caches")
    args = parser.parse_args()
    run(args.input_dir, args.output_dir)
