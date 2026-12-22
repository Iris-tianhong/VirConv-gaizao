"""Fit local inverse-depth planes using a completed G1A cache."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .export_g1a import digest, save_npz, write_json
from .metrics import RANGES


def neighbor_offsets(radius):
    offsets = np.arange(-radius, radius + 1)
    dx, dy = (grid.ravel() for grid in np.meshgrid(offsets, offsets))
    neighbors = (dx != 0) | (dy != 0)
    return dx[neighbors], dy[neighbors]


def depth_windows(depth, u, v, dx, dy, instances, center_instances=None):
    height, width = depth.shape
    x, y = u[:, None] + dx, v[:, None] + dy
    in_image = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y = x.clip(0, width - 1), y.clip(0, height - 1)
    z = depth[y, x].astype(np.float64)
    valid = in_image & np.isfinite(z) & (z > 0)
    edge = np.zeros(len(u), dtype=bool)
    if instances is not None:
        center = instances[v, u] if center_instances is None else center_instances
        same_instance = instances[y, x] == center[:, None]
        edge = (center > 0) & ~(in_image & same_instance).all(axis=1)
        valid &= same_instance
    return z, valid, edge


def trim_inverse_depth_plane(coefficients, design, rho, valid, min_support, tolerance_m):
    """Refit a dominant plane after discarding samples outside its depth tolerance."""
    estimated = np.einsum("ij,kj->ik", coefficients, design)
    valid_prediction = estimated > 0
    z = 1.0 / rho
    error_m = np.abs(1.0 / np.where(valid_prediction, estimated, 1.0) - z)
    inliers = valid & valid_prediction & (error_m <= tolerance_m)
    count = inliers.sum(axis=1)
    weights = inliers.astype(np.float64)
    normal = np.einsum("ij,jk,jl->ikl", weights, design, design)
    keep = ((count >= min_support) & (5 * count >= 3 * valid.sum(axis=1)) &
            (np.linalg.det(normal) > 1e-6 * count.astype(float) ** 3))
    intercept = np.full(len(count), np.nan)
    if keep.any():
        rhs = np.einsum("ij,jk->ik", (weights * rho)[keep], design)
        fitted = np.linalg.solve(normal[keep], rhs[:, :, None])[:, :, 0]
        refit_rho = np.einsum("ij,kj->ik", fitted, design)
        refit_z = 1.0 / np.where(refit_rho > 0, refit_rho, 1.0)
        stable = (~inliers[keep] | ((refit_rho > 0) & (np.abs(refit_z - z[keep]) <= tolerance_m))).all(axis=1)
        intercept[np.flatnonzero(keep)[stable]] = fitted[stable, 0]
    return intercept


def fit_reference_depth(depth, u, v, radius, min_support, instances=None,
                        center_instances=None, trim_m=None):
    """Return camera-z predictions at withheld center pixels and support counts."""
    dx, dy = neighbor_offsets(radius)
    design = np.column_stack((np.ones(len(dx)), dx / radius, dy / radius))
    moments = (design[:, :, None] * design[:, None, :]).reshape(-1, 9)
    reference = np.full(len(u), np.nan, dtype=np.float32)
    support = np.zeros(len(u), dtype=np.int32)
    mask_edge = np.zeros(len(u), dtype=bool)

    for start in range(0, len(u), 2048):
        rows = slice(start, start + 2048)
        targets = None if center_instances is None else center_instances[rows]
        z, valid, mask_edge[rows] = depth_windows(depth, u[rows], v[rows], dx, dy, instances,
                                                 center_instances=targets)
        support[rows] = valid.sum(axis=1)
        eligible = np.flatnonzero(support[rows] >= min_support)
        valid = valid[eligible]
        rho = 1.0 / np.where(valid, z[eligible], 1.0)
        weights = valid.astype(np.float64)

        # Start with least squares, then apply three Huber reweighting updates.
        for iteration in range(4):
            normal = np.einsum("ij,jk->ik", weights, moments).reshape(-1, 3, 3)
            # Reject collinear or ill-conditioned support, accounting for weight scale.
            stable = np.linalg.det(normal) > 1e-6 * normal[:, 0, 0] ** 3
            eligible, valid, rho, weights = (a[stable] for a in (eligible, valid, rho, weights))
            if not len(eligible):
                break
            target = np.einsum("ij,jk->ik", weights * rho, design)
            coefficients = np.linalg.solve(normal[stable], target[:, :, None])[:, :, 0]
            if iteration == 3:
                center_rho = coefficients[:, 0]
                if trim_m is not None:
                    center_rho = trim_inverse_depth_plane(coefficients, design, rho, valid, min_support, trim_m)
                positive = np.isfinite(center_rho)
                positive[positive] = center_rho[positive] > 0
                reference[start + eligible[positive]] = 1.0 / center_rho[positive]
                break
            error = rho - np.einsum("ij,kj->ik", coefficients, design)
            error_median = np.nanmedian(np.where(valid, error, np.nan), axis=1)
            deviation = np.abs(error - error_median[:, None])
            mad = np.nanmedian(np.where(valid, deviation, np.nan), axis=1)
            cutoff = 1.345 * np.maximum(1.4826 * mad, 1e-5)
            weights = valid * np.minimum(1.0, cutoff[:, None] / np.maximum(np.abs(error), 1e-12))

    return reference, support, mask_edge


def score_frame(cache, frame, radius, min_support, mask_dir):
    record = json.loads((cache / "frames" / (frame + ".json")).read_text(encoding="utf-8"))
    row_path = cache / "virtual_points" / (frame + ".npz")
    if digest(row_path) != record["rows_sha256"]:
        raise ValueError(frame + ": G1A virtual-point checksum failed")
    with np.load(str(row_path), allow_pickle=False) as rows:
        detector = (rows["population"] == 1) & rows["is_detector_vp"]
        result = {name: rows[name][detector] for name in (
            "point_id", "u", "v", "object_class", "object_id", "distance", "d_pred", "d_gt",
            "signed_error", "valid_gt", "source_pixel_aligned", "is_input_observed")}
    if len(result["u"]) != record["detector_vp"] or result["valid_gt"].sum() != record["detector_vp_with_gt"]:
        raise ValueError(frame + ": detector counts differ from G1A frame record")

    with np.load(str(cache / "maps" / (frame + ".npz")), allow_pickle=False) as maps:
        depth = maps["d_pred"]
        gt_depth = maps["gt_depth"]
    if depth.ndim != 2 or depth.shape != gt_depth.shape:
        raise ValueError(frame + ": incompatible prediction and GT grids")

    u, v = result["u"].astype(np.int32), result["v"].astype(np.int32)
    height, width = depth.shape
    aligned = result["source_pixel_aligned"]
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if np.any(aligned & ~inside) or not np.allclose(
            result["d_pred"][aligned], depth[v[aligned], u[aligned]], atol=0.1, rtol=0.005):
        raise ValueError(frame + ": detector pixel/depth alignment failed")
    labelled = result["valid_gt"]
    if np.any(labelled & (~aligned | result["is_input_observed"])) or not np.array_equal(
            result["d_gt"][labelled], gt_depth[v[labelled], u[labelled]]):
        raise ValueError(frame + ": detector GT alignment or input exclusion failed")

    instances = None
    if mask_dir is not None:
        instances = np.load(str(mask_dir / (frame + ".npy")), allow_pickle=False)
        if (instances.shape != depth.shape or instances.dtype.kind not in "iu" or
                np.any(instances < 0)):
            raise ValueError(frame + ": Car instance IDs must be nonnegative integers on the G1A grid")

    reference, support, edge = fit_reference_depth(depth, u[aligned], v[aligned],
                                                   radius, min_support, instances)
    result["reference_depth"] = np.full(len(u), np.nan, dtype=np.float32)
    result["support_count"] = np.zeros(len(u), dtype=np.int32)
    result["reference_depth"][aligned] = reference
    result["support_count"][aligned] = support
    result["valid_fit"] = np.isfinite(result["reference_depth"])
    result["signed_residual_m"] = result["d_pred"] - result["reference_depth"]
    result["abs_inverse_depth_residual"] = np.abs(1.0 / result["d_pred"] - 1.0 / result["reference_depth"])
    if instances is not None:
        result["car_instance_id"] = np.zeros(len(u), dtype=instances.dtype)
        result["car_mask_edge"] = np.zeros(len(u), dtype=bool)
        result["car_instance_id"][aligned] = instances[v[aligned], u[aligned]]
        result["car_mask_edge"][aligned] = edge
    return result


COUNTS = ("total", "with_gt", "with_fit", "with_fit_and_gt")


def coverage_rows(result):
    groups = {"detector": np.ones(len(result["u"]), dtype=bool),
              "car_2d_roi": result["object_class"] == "Car"}
    if "car_instance_id" in result:
        car = result["car_instance_id"] > 0
        edge = result["car_mask_edge"]
        groups.update(car_mask_projection=car, car_mask_interior=car & ~edge,
                      car_mask_edge=car & edge)
    distance = result["distance"]
    ranges = [("all", np.ones(len(distance), dtype=bool))]
    ranges.extend((name, (distance >= lo) & (distance < hi)) for name, lo, hi in RANGES)
    gt, fit = result["valid_gt"], result["valid_fit"]
    for group, selected in groups.items():
        for name, in_range in ranges:
            base = selected & in_range
            yield (group, name), [int(mask.sum()) for mask in (base, base & gt, base & fit, base & fit & gt)]


def run(args):
    cache, output = args.input_dir.resolve(), args.output_dir.resolve()
    if cache == output or cache in output.parents:
        raise ValueError("use a new output directory outside the G1A cache")
    config = json.loads((cache / "export_config.json").read_text(encoding="utf-8"))
    complete = json.loads((cache / "export_summary.json").read_text(encoding="utf-8"))
    available = config["frame_ids"]
    if complete["status"] != "COMPLETE" or complete["num_frames"] != len(available) or complete["mode"] != "independent":
        raise ValueError("a completed G1A independent-mode export is required")
    frames = args.frames or available
    if len(set(frames)) != len(frames) or set(frames) - set(available):
        raise ValueError("--frames must be unique frame IDs present in the G1A cache")
    radius = args.window_size // 2
    if args.window_size < 3 or args.window_size % 2 != 1 or not 3 <= args.min_support < args.window_size ** 2:
        raise ValueError("use an odd window of at least 3 pixels and 3 to window_size²-1 support points")

    output.mkdir(parents=True, exist_ok=False)
    totals = {}
    with (output / "coverage.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("frame_id", "group", "distance_bin") + COUNTS)
        for frame in frames:
            result = score_frame(cache, frame, radius, args.min_support, args.car_mask_dir)
            save_npz(output / "virtual_points" / (frame + ".npz"), result)
            for key, counts in coverage_rows(result):
                writer.writerow((frame,) + key + tuple(counts))
                totals[key] = [a + b for a, b in zip(totals.get(key, [0] * len(COUNTS)), counts)]

    aggregate = []
    for (group, name), counts in totals.items():
        total, gt, fit, both = counts
        aggregate.append(dict(zip(COUNTS, counts), group=group, distance_bin=name,
                              gt_coverage=gt / total if total else None,
                              fit_coverage=fit / total if total else None,
                              joint_coverage=both / total if total else None))
    write_json(output / "summary.json", {"status": "COMPLETE", "input_dir": str(cache),
               "frame_ids": frames, "window_size": args.window_size, "min_support": args.min_support,
               "car_mask_dir": str(args.car_mask_dir.resolve()) if args.car_mask_dir else None,
               "gt_provenance": config.get("gt_provenance"), "coverage": aggregate})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="completed G1A export directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory outside the cache")
    parser.add_argument("--frames", nargs="+", help="frame IDs to process, defaults to the entire cache")
    parser.add_argument("--window-size", type=int, default=7)
    parser.add_argument("--min-support", type=int, default=12)
    parser.add_argument("--car-mask-dir", type=Path, help="optional integer Car instance ID maps named <frame>.npy")
    run(parser.parse_args())
