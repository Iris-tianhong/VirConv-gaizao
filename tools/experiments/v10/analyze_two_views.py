"""Evaluate rear-tail ranking after re-rendering the same virtual points from multiple views."""

import argparse
import json
from pathlib import Path

import numpy as np

from .analyze_local_depth_residual import evaluate_group, frame_rows, write_csv
from .export_g1a import SHAPE, save_npz, write_json
from .metrics import RANGES
from .run_local_depth_residual import depth_windows, neighbor_offsets


SIDE_CENTER = (1.0, -0.35, 0.0)  # Camera coordinates: right, down, forward.
EXTRA_CENTERS = {"upper_left": (-1.0, -0.35, 0.0), "lower_right": (1.0, 0.35, 0.0),
                 "lower_left": (-1.0, 0.35, 0.0)}
LOOK_DEPTH = 25.0
RADIUS = 3
MIN_NEIGHBORS = 6
DEPTH_GAP_M = 0.75
SCORES = ("median_residual_m", "original_score", "oblique_score", "two_view_score")


def camera_geometry(path):
    values = {key: np.fromstring(value, sep=" ") for key, value in
              (line.split(":", 1) for line in path.read_text().splitlines() if ":" in line)}
    projection = values["P2"].reshape(3, 4)
    intrinsics = projection[:, :3]
    lidar_to_rect = values["R0_rect"].reshape(3, 3) @ values["Tr_velo_to_cam"].reshape(3, 4)
    return intrinsics, lidar_to_rect, np.linalg.solve(intrinsics, projection[:, 3])


def load_camera(path):
    intrinsics, lidar_to_rect, offset = camera_geometry(path)
    lidar_to_rect[:, 3] += offset
    return intrinsics, lidar_to_rect


def look_rotation(center):
    forward = np.array([0.0, 0.0, LOOK_DEPTH]) - center
    forward /= np.linalg.norm(forward)
    right = np.cross([0.0, 1.0, 0.0], forward)
    right /= np.linalg.norm(right)
    return np.stack((right, np.cross(forward, right), forward))


def render_view(cloud, intrinsics, center, rotation, shape):
    points = np.einsum("ij,kj->ik", cloud - center, rotation)
    z = points[:, 2]
    homogeneous = np.einsum("ij,kj->ik", points, intrinsics)
    with np.errstate(divide="ignore", invalid="ignore"):
        pixel = np.rint(homogeneous[:, :2] / z[:, None])
    height, width = shape
    inside = (np.isfinite(z) & (z > 0) & (pixel[:, 0] >= 0) & (pixel[:, 0] < width) &
              (pixel[:, 1] >= 0) & (pixel[:, 1] < height))
    uv = np.full((len(points), 2), -1, dtype=np.int32)
    uv[inside] = pixel[inside].astype(np.int32)
    indices = np.flatnonzero(inside)
    keys = uv[inside, 1] * width + uv[inside, 0]
    ordered = np.lexsort((indices, z[inside], keys))
    _, first = np.unique(keys[ordered], return_index=True)
    winners = indices[ordered[first]]
    point_map = np.full(shape, -1, dtype=np.int32)
    depth_map = np.zeros(shape, dtype=np.float32)
    u, v = uv[winners].T
    point_map[v, u] = winners
    depth_map[v, u] = z[winners]
    return uv, z, point_map, depth_map


def score_queries(render, query, point_instances=None, query_instances=None, return_counts=False):
    uv, z, point_map, depth_map = render
    coords = uv[query]
    inside = coords[:, 0] >= 0
    u, v = coords[inside].T
    visible = np.zeros(len(query), dtype=bool)
    visible[inside] = point_map[v, u] == query[inside]
    dx, dy = neighbor_offsets(RADIUS)
    instance_map = None
    if point_instances is not None:
        instance_map = np.zeros_like(point_map)
        occupied = point_map >= 0
        instance_map[occupied] = point_instances[point_map[occupied]]
    targets = query_instances[inside] if query_instances is not None else None
    depths, valid, _ = depth_windows(depth_map, u, v, dx, dy, instance_map, center_instances=targets)
    count = valid.sum(axis=1)
    nearer = (valid & (depths < z[query[inside], None] - DEPTH_GAP_M)).sum(axis=1)
    score = np.full(len(query), np.nan)
    eligible = count >= MIN_NEIGHBORS
    score[np.flatnonzero(inside)[eligible]] = nearer[eligible] / count[eligible]
    if return_counts:
        counts = np.zeros(len(query), dtype=np.int16)
        counts[inside] = count
        return coords, visible, score, counts
    return coords, visible, score


def load_cloud(path, camera):
    with np.load(str(path), allow_pickle=False) as rows:
        source = rows["population"] == 1
        xyz = np.column_stack([rows[name][source] for name in ("x_pred", "y_pred", "z_pred")])
        ids = rows["point_id"][source]
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError("G1A source IDs do not match the original cloud row indices")
    cloud = np.einsum("ij,kj->ik", xyz, camera[:, :3]) + camera[:, 3]
    return cloud


def run(source, calib_dir, output, more_views=False):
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
    centers = {"original": (0.0, 0.0, 0.0), "oblique": SIDE_CENTER}
    scores = SCORES
    if more_views:
        centers.update(EXTRA_CENTERS)
        scores += ("two_view_max_score", "five_view_score", "five_view_max_score")
    views = [(name, np.array(center), look_rotation(np.array(center))) for name, center in centers.items()]
    parts = []
    for frame in frames:
        rows = frame_rows(source, cache, frame, dx, dy, config["min_support"], mask_dir)
        intrinsics, camera = load_camera(calib_dir / (frame + ".txt"))
        cloud = load_cloud(cache / "virtual_points" / (frame + ".npz"), camera)
        query = rows["point_id"]
        if np.any((query < 0) | (query >= len(cloud))) or not np.allclose(
                cloud[query, 2], rows["d_pred"], atol=0.02, rtol=0.001):
            raise ValueError(frame + ": detector IDs or depths do not match the original cloud")
        for name, position, orientation in views:
            render = render_view(cloud, intrinsics, position, orientation, SHAPE)
            coords, visible, score = score_queries(render, query)
            rows[name + "_u"], rows[name + "_v"] = coords.T
            rows[name + "_visible"] = visible
            rows[name + "_score"] = score
        aligned = (np.abs(rows["original_u"] - rows["u"]) <= 1) & (np.abs(rows["original_v"] - rows["v"]) <= 1)
        if len(aligned) and aligned.mean() < 0.99:
            raise ValueError(frame + ": original projection does not reproduce the cached pixels")
        rows["two_view_score"] = (rows["original_score"] + rows["oblique_score"]) / 2
        if more_views:
            view_scores = np.stack([rows[name + "_score"] for name in centers])
            rows["two_view_max_score"] = view_scores[:2].max(axis=0)
            rows["five_view_score"] = view_scores.mean(axis=0)
            rows["five_view_max_score"] = view_scores.max(axis=0)
        parts.append(rows)
    rows = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    distance = rows["distance"]
    metrics = []
    for group, low, high in (("all", 0, np.inf),) + RANGES:
        selected = (distance >= low) & (distance < high)
        subset = {name: values[selected] for name, values in rows.items()}
        subset["valid_fit"] = np.ones(int(selected.sum()), dtype=bool)
        result, _ = evaluate_group(subset, group, scores)
        metrics.extend(result)
    stratified = {}
    for name in scores:
        bins = [row for row in metrics if row["score"] == name and row["distance_bin"] != "all" and row["common_positive"]]
        positives = sum(row["common_positive"] for row in bins)
        stratified[name] = sum(row["top10_recall"] * row["common_positive"] for row in bins) / positives if positives else None
    output.mkdir(parents=True, exist_ok=False)
    save_npz(output / "points.npz", rows)
    write_csv(output / "metrics.csv", list(metrics[0]), metrics)
    write_json(output / "summary.json", {"status": "COMPLETE", "frame_ids": frames, "input_dir": str(source),
               "oblique_center_m": list(SIDE_CENTER), "camera_centers_m": centers,
               "look_depth_m": LOOK_DEPTH, "window_radius_px": RADIUS,
               "min_neighbors": MIN_NEIGHBORS, "nearer_depth_gap_m": DEPTH_GAP_M, "metrics": metrics,
               "top10_recall_by_distance_budget": stratified})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="completed local residual export")
    parser.add_argument("--calib-dir", type=Path, required=True, help="KITTI training/calib directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--more-views", action="store_true", help="add three oblique views and compare mean and maximum")
    args = parser.parse_args()
    run(args.input_dir, args.calib_dir, args.output_dir, args.more_views)
