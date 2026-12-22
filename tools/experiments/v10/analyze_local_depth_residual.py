"""Compare rear-tail rankings on the common labelled Car 2D ROI population."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .export_g1a import write_json
from .metrics import RANGES, binary_metrics, risk_lift
from .run_local_depth_residual import depth_windows, neighbor_offsets


THRESHOLD_M = 2.0
FRACTION = 0.1
SCORES = ("distance", "median_residual_m", "plane_residual_m")


def frame_rows(source, cache, frame, dx, dy, min_support, mask_dir, include_unlabelled=False):
    with np.load(str(source / "virtual_points" / (frame + ".npz")), allow_pickle=False) as points:
        labelled = points["valid_gt"] & ~points["is_input_observed"]
        selected = (points["object_class"] == "Car") & points["source_pixel_aligned"]
        if not include_unlabelled:
            selected &= labelled
        rows = {name: points[name][selected] for name in (
            "point_id", "object_id", "u", "v", "d_pred", "d_gt", "distance",
            "signed_error", "reference_depth", "valid_fit", "signed_residual_m", "support_count")}
        rows["valid_gt"] = labelled[selected]
    rows["frame_id"] = np.full(len(rows["u"]), frame, dtype="U6")
    rows["plane_residual_m"] = rows.pop("signed_residual_m")
    rows["median_depth"] = np.full(len(rows["u"]), np.nan)
    if len(rows["u"]):
        with np.load(str(cache / "maps" / (frame + ".npz")), allow_pickle=False) as maps:
            depth = maps["d_pred"]
        u, v = rows["u"].astype(np.int32), rows["v"].astype(np.int32)
        height, width = depth.shape
        if np.any((u < 0) | (u >= width) | (v < 0) | (v >= height)) or not np.allclose(
                rows["d_pred"], depth[v, u], atol=0.1, rtol=0.005):
            raise ValueError(frame + ": detector pixel/depth alignment failed")
        instances = np.load(str(mask_dir / (frame + ".npy")), allow_pickle=False) if mask_dir else None
        if instances is not None and (instances.shape != depth.shape or instances.dtype.kind not in "iu" or
                                      np.any(instances < 0)):
            raise ValueError(frame + ": invalid Car instance grid")
        z, valid, _ = depth_windows(depth, u, v, dx, dy, instances)
        if not np.array_equal(valid.sum(axis=1), rows["support_count"]):
            raise ValueError(frame + ": median and plane use different neighborhood support")
        eligible = valid.sum(axis=1) >= min_support
        rows["median_depth"][eligible] = np.nanmedian(np.where(valid[eligible], z[eligible], np.nan), axis=1)
    rows["median_residual_m"] = rows["d_pred"] - rows["median_depth"]
    return rows


def evaluate_group(rows, group, scores=SCORES):
    error = rows["signed_error"]
    if not np.isfinite(error).all():
        raise ValueError("labelled depth errors must be finite")
    common = rows["valid_fit"].copy()
    for name in scores:
        common &= np.isfinite(rows[name])
    positive = error > THRESHOLD_M
    err = error[common]
    metrics = []
    for name in scores:
        score = rows[name][common]
        pr = binary_metrics(err, score, THRESHOLD_M) if len(err) else {"auprc": None, "prevalence": None}
        lift = risk_lift(err, score, fraction=FRACTION, threshold=THRESHOLD_M) if len(err) else None
        metrics.append({"distance_bin": group, "score": name, "labelled": len(error),
                        "labelled_positive": int(positive.sum()), "common": len(err),
                        "common_positive": int((positive & common).sum()), "prevalence": pr["prevalence"],
                        "auprc": pr["auprc"], "top10_recall": min(1.0, FRACTION * lift) if lift is not None else None})
    return metrics, common


def audit_cases(rows, group, common):
    """Select extreme cases, at most one per frame/object for each error type and bin."""
    indices = np.flatnonzero(common)
    order = indices[np.argsort(-rows["plane_residual_m"][indices], kind="mergesort")]
    if not len(order):
        return
    boundary = rows["plane_residual_m"][order[int(np.ceil(FRACTION * len(order))) - 1]]
    error = rows["signed_error"]
    for kind, ordered, eligible in (
            ("high_score_false_positive", order, (rows["plane_residual_m"] >= boundary) & (error <= THRESHOLD_M)),
            ("low_score_false_negative", order[::-1], (rows["plane_residual_m"] < boundary) & (error > THRESHOLD_M))):
        objects = set()
        for index in ordered[eligible[ordered]]:
            key = (rows["frame_id"][index], rows["object_id"][index])
            if key in objects:
                continue
            objects.add(key)
            yield dict({name: values[index].item() for name, values in rows.items()},
                       distance_bin=group, case=kind)
            if len(objects) == 2:
                break


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def run(source, output):
    source, output = source.resolve(), output.resolve()
    config = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    frames = config["frame_ids"]
    if config["status"] != "COMPLETE" or not frames or len(set(frames)) != len(frames):
        raise ValueError("a completed local depth residual export is required")
    cache = Path(config["input_dir"]).resolve()
    if any(root == output or root in output.parents for root in (source, cache)):
        raise ValueError("use a new output directory outside the input caches")
    mask_dir = Path(config["car_mask_dir"]) if config["car_mask_dir"] else None
    dx, dy = neighbor_offsets(config["window_size"] // 2)
    parts = [frame_rows(source, cache, frame, dx, dy, config["min_support"], mask_dir) for frame in frames]
    rows = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    distance = rows["distance"]
    metrics, _ = evaluate_group(rows, "all")
    cases = []
    for group, low, high in RANGES:
        in_range = (distance >= low) & (distance < high)
        subset = {name: values[in_range] for name, values in rows.items()}
        results, common = evaluate_group(subset, group)
        metrics.extend(results)
        cases.extend(audit_cases(subset, group, common))
    stratified = {}
    for name in SCORES:
        bins = [row for row in metrics if row["score"] == name and row["distance_bin"] != "all" and
                row["top10_recall"] is not None]
        positives = sum(row["common_positive"] for row in bins)
        stratified[name] = sum(row["top10_recall"] * row["common_positive"] for row in bins) / positives if positives else None

    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "metrics.csv", list(metrics[0]), metrics)
    write_csv(output / "cases.csv", ["case", "distance_bin"] + list(rows), cases)
    write_json(output / "summary.json", {"status": "COMPLETE", "input_dir": str(source),
               "frame_ids": frames, "population": "detector VP in Car GT 2D box ROIs",
               "window_size": config["window_size"], "rear_tail_threshold_m": THRESHOLD_M,
               "top_fraction": FRACTION, "top10_recall_by_distance_budget": stratified,
               "metrics": metrics, "case_count": len(cases)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="completed local residual export")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory outside the input caches")
    args = parser.parse_args()
    run(args.input_dir, args.output_dir)
