"""Offline G1A metrics, paired frame bootstrap and human-readable report."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .export_g1a import digest, write_json
from .metrics import SIGNALS, RANGES, evaluate, bootstrap


def population_mask(rows, scope):
    pixel = rows["population"] == 0
    source = ~pixel
    if scope == "all":
        mask = pixel
    elif scope == "foreground":
        mask = pixel & rows["is_foreground"]
    elif scope == "background":
        mask = pixel & ~rows["is_foreground"]
    elif scope == "object":
        mask = pixel & (rows["object_id"] >= 0)
    elif scope == "source":
        mask = source
    elif scope == "detector":
        mask = source & rows["is_detector_vp"]
    elif scope in ("Car", "Pedestrian", "Cyclist"):
        mask = source & rows["is_detector_vp"] & (rows["object_class"] == scope)
    else:
        raise ValueError("unknown scope: "+scope)
    return mask & rows["valid_gt"] & ~rows["is_input_observed"]


def load_scope(root, frames, scope, cluster_ids):
    errors, clusters = [], []
    values = {name: [] for name in SIGNALS}
    contributing = []
    for frame in frames:
        with np.load(str(root / "virtual_points" / (frame+".npz")), allow_pickle=False) as rows:
            mask = population_mask(rows, scope)
            errors.append(rows["abs_error"][mask])
            clusters.append(np.full(int(mask.sum()), cluster_ids[frame], dtype=np.int32))
            for name in SIGNALS:
                values[name].append(rows[name][mask])
            if mask.any():
                contributing.append(frame)
    return (np.concatenate(errors), {key: np.concatenate(value) for key, value in values.items()},
            np.concatenate(clusters), contributing)


def number(value):
    return "NA" if value is None else "{:.5g}".format(value)


def make_report(summary):
    scopes = summary["scopes"]
    lines = ["# G1A: Virtual Point Uncertainty Ranking", "",
             "Decision: **{}** (exploratory project screening; not a publication significance claim).".format(summary["decision"]), "",
             "Frames: {}; mode: {}; bootstrap unit: {}.".format(summary["num_frames"], summary["mode"], summary["bootstrap_unit"]), "",
             "Detector GT coverage: {} / {} = {}.".format(summary["num_detector_vp_with_gt"],
               summary["num_detector_vp"], number(summary["detector_gt_coverage"])), "",
             "Depth error is camera-z in metres; range is LiDAR Euclidean distance from predicted geometry.", "",
             "AUSE integrates 101 removal fractions on [0,1]; r=1 is the lowest-score-group limit. "
             "Ties use fractional expected retention. Raw AUSE is in metres; normalized AUSE divides by the scope MAE. "
             "Random MAE is its exact expectation, so no Monte Carlo sampling is needed.", "",
             "PENet has no calibrated reliability output. Fusion entropy is a heuristic of branch mixing weights. "
             "The depth branch also consumes RGB-derived depth: disagreement is not independent ensemble variance.", "",
             "Object classes are GT **2D box ROIs**, with smaller overlapping boxes winning; "
             "they are not semantic masks or proven visible 3D surfaces. "
             "Foreground/background is reported only with explicit binary masks.", "",
             "Detector population is the canonical unrotated view after original source VP selection, "
             "FOV, original x-bin input discard and voxel bounds. It is not every TTA rotation or an "
             "exact replay of an earlier process RNG. Source points retain original float16 geometry. "
             "Input-supported GT pixels are excluded.", "", "## Overall raw AUSE", "",
             "| Signal | "+" | ".join(scopes)+" |", "|---|"+"---:|"*len(scopes)]
    for signal in SIGNALS:
        lines.append("| "+signal+" | "+" | ".join(number(scopes[s].get("signals", {}).get(signal, {}).get("ause")) for s in scopes)+" |")
    lines.extend(["", "## Detector distance-conditioned raw AUSE", "",
                  "| Signal | "+" | ".join(name for name, _, _ in RANGES)+" |", "|---|---:|---:|---:|---:|"])
    bins = summary["distance_conditioned"]
    for signal in SIGNALS:
        lines.append("| "+signal+" | "+" | ".join(number(bins[name].get("signals", {}).get(signal, {}).get("ause")) for name, _, _ in RANGES)+" |")
    lines.extend(["", "## Detector error and coverage by range", "",
                  "| Range | Labelled/total | MAE | Median | RMSE | P90 | P95 | >2m |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name, _, _ in RANGES:
        err = bins[name].get("error", {})
        cov = summary["coverage_by_range"][name]
        lines.append("| {} | {}/{} | {} |".format(name, cov["with_gt"], cov["total"],
          " | ".join(number(err.get(key)) for key in ("mae", "median", "rmse", "p90", "p95", "ratio_gt_2m"))))
    lines.extend(["", "## Detector high-error ranking", "",
                  "| Signal | >1m AP | >2m AP | >4m AP | Top10% >2m risk lift |", "|---|---:|---:|---:|---:|"])
    for signal, metrics in scopes.get("detector", {}).get("signals", {}).items():
        lines.append("| {} | {} | {} |".format(signal, " | ".join(number(metrics["tail"][str(t)]["auprc"]) for t in (1,2,4)),
                                               number(metrics["risk_lift_top10_2m"])))
    lines.extend(["", "## Paired pooled-point bootstrap (delta = signal - distance)", "",
                  "| Signal | Median delta | 95% CI | Familywise 95% CI |", "|---|---:|---|---|"])
    for signal, stats in summary["bootstrap"].get("comparisons", {}).items():
        lines.append("| {} | {} | {} | {} |".format(signal, number(stats.get("median_delta_ause")),
                                                   stats.get("ci95"), stats.get("familywise_ci95")))
    lines.extend(["", "## Limits and required interpretation", ""])
    lines.extend("- "+warning for warning in summary["warnings"])
    lines.extend(["", "G1A only tests ranking. A positive screen enters G1B scale calibration; "
                  "it does not validate Gaussianity, spreading scale, detector AP or the complete research novelty.", ""])
    return "\n".join(lines)


def plots(summary, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    target.mkdir(parents=True, exist_ok=True)
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(str(target / name), dpi=160)
        plt.close(fig)
    for scope in ("all", "detector"):
        result = summary["scopes"].get(scope, {})
        if not result.get("n"):
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(result["removal"], result["oracle"], color="black", label="oracle")
        ax.plot(result["removal"], result["random"], "--", color="gray", label="random expectation")
        for name, stats in result["signals"].items():
            ax.plot(result["removal"], stats["curve"], label=name)
        ax.set(xlabel="Fraction removed", ylabel="Retained camera-z MAE (m)", title=scope)
        ax.legend(fontsize=8)
        save(fig, "sparsification_{}.png".format(scope))
    bins = summary["distance_conditioned"]
    labels = [name for name, _, _ in RANGES]
    fig, ax = plt.subplots(figsize=(7, 4))
    for key in ("mae", "median", "p90"):
        ax.plot(labels, [bins[name].get("error", {}).get(key, np.nan) for name in labels], marker="o", label=key)
    ax.set(xlabel="Predicted LiDAR range (m)", ylabel="Depth error (m)", title="Detector VP error")
    ax.legend()
    save(fig, "error_vs_distance.png")
    detector = summary["scopes"].get("detector", {})
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, stats in detector.get("signals", {}).items():
        ax.plot(np.arange(5, 100, 10), [b.get("mae", np.nan) for b in stats["error_percentile_bins"]], marker="o", label=name)
    ax.set(xlabel="Score percentile (ascending)", ylabel="MAE (m)", title="Detector VP")
    if detector.get("signals"):
        ax.legend(fontsize=8)
    save(fig, "error_vs_uncertainty.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in SIGNALS:
        ax.plot(labels, [bins[b].get("signals", {}).get(name, {}).get("ause", np.nan) for b in labels], marker="o", label=name)
    ax.set(xlabel="Predicted LiDAR range (m)", ylabel="Raw AUSE (m)")
    ax.legend(fontsize=8)
    save(fig, "ause_by_distance.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    metrics = detector.get("signals", {})
    ax.bar(list(metrics), [m.get("risk_lift_top10_2m") or np.nan for m in metrics.values()])
    ax.axhline(1., color="black", linestyle="--")
    ax.set(ylabel="Top10% risk lift for >2m error")
    ax.tick_params(axis="x", labelrotation=15)
    save(fig, "risk_lift.png")


def run(args):
    if args.bootstrap < 0:
        raise ValueError("bootstrap repeats must be >=0")
    root = args.input_dir.resolve()
    config = json.loads((root / "export_config.json").read_text(encoding="utf-8"))
    complete = json.loads((root / "export_summary.json").read_text(encoding="utf-8"))
    frames = config["frame_ids"]
    if complete["status"] != "COMPLETE" or complete["num_frames"] != len(frames):
        raise ValueError("export is incomplete")
    records = []
    for frame in frames:
        record = json.loads((root / "frames" / (frame+".json")).read_text(encoding="utf-8"))
        if record["rows_sha256"] != digest(root / "virtual_points" / (frame+".npz")):
            raise ValueError("virtual-point export checksum failed: "+frame)
        records.append(record)
    if args.bootstrap_unit == "sequence":
        names = [config["gt_manifest"].get(frame, {}).get("sequence", "") for frame in frames]
        if any(not name for name in names):
            raise ValueError("sequence bootstrap requires sequence for every GT manifest frame")
    else:
        names = frames
    groups = sorted(set(names))
    group_index = {name: i for i, name in enumerate(groups)}
    cluster_ids = {frame: group_index[name] for frame, name in zip(frames, names)}
    scopes = ["all", "object", "source", "detector", "Car", "Pedestrian", "Cyclist"]
    if config["foreground_dir"]:
        scopes[1:1] = ["foreground", "background"]
    summary = {"num_frames": len(frames), "mode": config["mode"], "bootstrap_unit": args.bootstrap_unit,
               "export_config": config, "scopes": {}, "warnings": [], "distance_conditioned": {}}
    # Process one population at a time to avoid storing all full-image samples twice.
    for scope in scopes:
        print("evaluating "+scope, flush=True)
        error, scores, cluster, contributing = load_scope(root, frames, scope, cluster_ids)
        summary["scopes"][scope] = evaluate(error, scores)
        summary["scopes"][scope]["num_frames_with_gt"] = len(contributing)
        if scope == "detector":
            for name, lo, hi in RANGES:
                mask = (scores["distance"] >= lo) & (scores["distance"] < hi)
                summary["distance_conditioned"][name] = evaluate(error[mask], {key: value[mask] for key, value in scores.items()})
            summary["bootstrap"] = bootstrap(error, scores, cluster, len(groups), args.bootstrap, args.seed)
        del error, scores, cluster
    summary["num_detector_vp"] = sum(r["detector_vp"] for r in records)
    summary["num_detector_vp_with_gt"] = sum(r["detector_vp_with_gt"] for r in records)
    summary["detector_gt_coverage"] = (summary["num_detector_vp_with_gt"] / summary["num_detector_vp"]
                                      if summary["num_detector_vp"] else None)
    summary["coverage_by_range"] = {name: {key: sum(r["coverage_by_range"][name][key] for r in records)
                                                  for key in ("total", "with_gt")} for name, _, _ in RANGES}
    summary["gt_input_pixels_excluded"] = sum(r["gt_pixels_input_excluded"] for r in records)
    detector = summary["scopes"]["detector"]
    comparisons = summary["bootstrap"].get("comparisons", {})
    candidates = [s for s in SIGNALS if s != "distance"] if detector.get("n") else []
    best = min(candidates, key=lambda name: detector["signals"][name]["ause"]) if candidates else None
    summary["best_signal"] = best
    summary["delta_ause_vs_distance"] = (detector["signals"][best]["ause"] - detector["signals"]["distance"]["ause"]) if best else None
    summary["bootstrap_ci95"] = comparisons.get(best, {}).get("ci95")
    strong = []
    for name in candidates:
        stats = detector["signals"][name]
        good_bins = [b for b, _, _ in RANGES if summary["distance_conditioned"][b].get("n", 0) > 0 and
                     summary["distance_conditioned"][b]["signals"][name]["ause"] <
                     min(summary["distance_conditioned"][b]["random_ause"], summary["distance_conditioned"][b]["signals"]["distance"]["ause"])]
        ci = comparisons.get(name, {}).get("familywise_ci95")
        if (ci and ci[1] < 0 and stats["ause"] < detector["random_ause"] and len(good_bins) >= 2 and
            any(b in good_bins for b in ("40_60", "60_plus")) and (stats["risk_lift_top10_2m"] or 0) > 1):
            strong.append(name)
    summary["strong_screen_signals"] = strong
    if config["smoke_only"]:
        decision = "SMOKE_ONLY"
    elif config["mode"] == "masked":
        decision = "DIAGNOSTIC_ONLY"
    elif not detector.get("n") or not comparisons:
        decision = "INSUFFICIENT_EVIDENCE"
    elif strong:
        decision = "EXPLORATORY_STRONG_GO"
    elif min(detector["signals"][s]["ause"] for s in SIGNALS) < detector["random_ause"]:
        decision = "EXPLORATORY_WEAK_GO"
    else:
        decision = "CURRENT_SIGNALS_NO_GO"
    summary["decision"] = decision
    summary["warnings"].append("No PENet train/evaluation raw-sequence overlap audit is available; establish disjoint held-out sequences before a publication claim.")
    summary["warnings"].append("20m range strata do not remove all residual distance confounding; distance is retained within each stratum as a baseline.")
    summary["warnings"].append("Bootstrap is point-pooled and paired; use sequence bootstrap if adjacent frames remain dependent. Finite GT coverage limits generalization to unlabelled VP.")
    summary["warnings"].append("Familywise CIs correct the three candidate-vs-distance comparisons. Bin improvements and tail lift are descriptive, not independently confirmed significance tests.")
    if config["mode"] == "masked":
        summary["warnings"].append("Masked mode uses 80% LiDAR input and regenerated source VP. Query points are LiDAR-hit pixels, not the original full-input off-ray VP distribution; no final GO/NO-GO is justified.")
    if not config["foreground_dir"]:
        summary["warnings"].append("No semantic foreground masks supplied; foreground/background metrics are unavailable. GT box ROIs do not replace them.")
    if summary["bootstrap"]["num_clusters_with_gt"] < 30:
        summary["warnings"].append("Fewer than 30 bootstrap clusters; confidence intervals can be unstable. This is a practical caution, not a scientific cutoff.")
    target = args.output_dir.resolve()
    target.mkdir(parents=True, exist_ok=True)
    draws = summary["bootstrap"].pop("draws", {})
    if draws:
        with open(str(target / "bootstrap_draws.csv"), "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["replicate"]+list(draws))
            for i in range(len(next(iter(draws.values())))):
                writer.writerow([i]+[draws[name][i] for name in draws])
    with open(str(target / "per_frame_metrics.csv"), "w", newline="", encoding="utf-8") as handle:
        columns = ["frame_id", "num_vp", "num_valid_gt", "mae"] + ["ause_"+s for s in SIGNALS]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for frame, record in zip(frames, records):
            with np.load(str(root / "virtual_points" / (frame+".npz")), allow_pickle=False) as rows:
                mask = population_mask(rows, "detector")
                result = evaluate(rows["abs_error"][mask], {s: rows[s][mask] for s in SIGNALS})
            line = {"frame_id": frame, "num_vp": record["detector_vp"], "num_valid_gt": result["n"], "mae": result.get("error", {}).get("mae")}
            line.update({"ause_"+s: result.get("signals", {}).get(s, {}).get("ause") for s in SIGNALS})
            writer.writerow(line)
    write_json(target / "summary.json", summary)
    (target / "report.md").write_text(make_report(summary), encoding="utf-8")
    plots(summary, target / "figures")
    print("{}: {}".format(decision, target / "summary.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--bootstrap-unit", choices=("frame", "sequence"), default="frame")
    p.add_argument("--seed", type=int, default=1024)
    run(p.parse_args())
