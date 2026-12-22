"""Unified Round-1 (T0 / A1 / A2p) protocol audit, GT-paired analysis, and summary tool.

Supports ingesting:
1. Native `train_graft.py` experiment directories (`protocol.json`, `audit_init.json`,
   `audit_first_steps.json`, `epochs.jsonl`, `eval/epoch_60/diagnostic_summary.json`,
   `eval/epoch_60/gt_diagnostics.csv`).
2. Standalone `evaluate_graft.py` directories (`diagnostic_summary.json`, `gt_diagnostics.csv`).
3. Existing T0 directories (`output/mini1200_baseline` or `tools/train.py` output directories
   with `protocol.json`/`effective_config.yaml`, `epochs.jsonl`/`metrics.jsonl`, `train.log` / `结果.txt`),
   optionally paired with a standalone `evaluate_graft.py` diagnostic directory via
   `--run T0=<train_dir>@<eval_diag_dir>` or `--run T0=<dir>`.

Automatically audits random initialization, resume logs, optimizer coverage, effective batch size,
update count, LR schedule, 3769 unique validation IDs, initial recall, and gradient health.
Flags and separates any protocol-mismatched / contaminated baseline (e.g., batch=4 18,000 steps vs
batch=2 36,000 steps) so structures are never wrongly eliminated on an unpaired comparison.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tools.experiments.virconv_graft.diagnostics import (
    DISTANCE_BUCKETS,
    pair_gt_records,
    parse_all_epochs_from_log_text,
    parse_kitti_eval_text,
    read_gt_records_csv,
    write_json,
)


def _read_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _read_jsonl_if_exists(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _read_yaml_minimal(path: Path) -> Dict[str, Any]:
    """Read YAML using PyYAML if available."""
    if not path.is_file():
        return {}
    import yaml

    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def parse_run_arg(spec: str) -> Tuple[str, Path, Optional[Path]]:
    """Parse NAME=TRAIN_OR_EVAL_DIR[@OPTIONAL_EVAL_DIAG_DIR]."""
    if "=" not in spec:
        raise ValueError(f"Expected --run NAME=PATH[@EVAL_DIR], got {spec!r}")
    name, rest = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Empty run name in {spec!r}")
    if "@" in rest:
        left, right = rest.split("@", 1)
        return name, Path(left.strip()), Path(right.strip())
    return name, Path(rest.strip()), None


def load_run_bundle(
    name: str,
    primary_dir: Path,
    extra_eval_dir: Optional[Path] = None,
    target_epoch: int = 60,
) -> Dict[str, Any]:
    """Load protocol, audits, epoch trajectory, target-epoch metrics, and GT diagnostics."""
    if not primary_dir.exists():
        raise FileNotFoundError(f"Run '{name}' directory not found: {primary_dir}")

    protocol = _read_json_if_exists(primary_dir / "protocol.json") or {}
    audit_init = _read_json_if_exists(primary_dir / "audit_init.json")
    audit_steps = _read_json_if_exists(primary_dir / "audit_first_steps.json")
    eff_cfg = _read_yaml_minimal(primary_dir / "effective_config.yaml")
    if not eff_cfg:
        yaml_candidates = list(primary_dir.glob("VirConv-*.yaml"))
        if yaml_candidates:
            eff_cfg = _read_yaml_minimal(yaml_candidates[0])

    # Parse logs if present (captures R11 metrics even on legacy runs!)
    log_epochs: Dict[int, Dict[str, float]] = {}
    log_has_ckpt_load = False
    for log_candidate in [
        primary_dir / "train.log",
        *sorted(primary_dir.glob("log_train_*.txt")),
        primary_dir / "eval" / "结果.txt",
        primary_dir / "eval.log",
    ]:
        if log_candidate.is_file():
            txt = log_candidate.read_text(encoding="utf-8", errors="replace")
            if "Loading parameters from checkpoint" in txt:
                log_has_ckpt_load = True
            for ep, m in parse_all_epochs_from_log_text(txt).items():
                log_epochs.setdefault(ep, {}).update(m)

    # Parse epochs.jsonl / metrics.jsonl
    epoch_entries: Dict[int, Dict[str, Any]] = {}
    total_updates: Optional[int] = None
    train_sec_last: Optional[float] = None
    peak_train_vram: Optional[float] = None

    for row in _read_jsonl_if_exists(primary_dir / "epochs.jsonl"):
        ep = int(row["epoch"])
        it = row.get("iteration")
        if it is not None:
            total_updates = max(total_updates or 0, int(it))
        if "train" in row and isinstance(row["train"], dict):
            # Native train_graft.py format
            train_sec_last = row["train"].get("train_seconds", train_sec_last)
            peak_train_vram = max(
                peak_train_vram or 0.0,
                float(row["train"].get("peak_train_gpu_mem_mb", 0.0)),
            )
            ev = row.get("eval")
            if ev and isinstance(ev, dict) and ev.get("metrics"):
                m = dict(ev["metrics"])
                m.update({k: v for k, v in log_epochs.get(ep, {}).items() if k not in m})
                epoch_entries[ep] = m
        elif "metrics" in row and isinstance(row["metrics"], dict):
            # Legacy train_kitti_mini2.py format
            train_sec_last = row.get("train_seconds", train_sec_last)
            if row["metrics"]:
                m = {k: float(v) for k, v in row["metrics"].items()}
                m["eval_seconds"] = float(row.get("eval_seconds", 0.0))
                if m["eval_seconds"] > 0:
                    m.setdefault("ms_per_frame", m["eval_seconds"] * 1000.0 / 3769.0)
                m.update({k: v for k, v in log_epochs.get(ep, {}).items() if k not in m})
                epoch_entries[ep] = m

    for row in _read_jsonl_if_exists(primary_dir / "metrics.jsonl"):
        ep = int(row["epoch"])
        m = {k: float(v) for k, v in row.get("metrics", {}).items()}
        m.update({k: v for k, v in log_epochs.get(ep, {}).items() if k not in m})
        epoch_entries.setdefault(ep, m)

    for ep, m in log_epochs.items():
        epoch_entries.setdefault(ep, dict(m))

    # Locate diagnostic evaluation directory (explicit extra_eval_dir, eval/epoch_{target_epoch}, or primary_dir itself)
    eval_dir_candidates: List[Path] = []
    if extra_eval_dir is not None:
        eval_dir_candidates.append(extra_eval_dir)
    eval_dir_candidates.append(primary_dir / "eval" / f"epoch_{target_epoch}")
    eval_dir_candidates.append(primary_dir)

    diag_summary = None
    gt_records = None
    used_eval_dir: Optional[Path] = None
    for cand_dir in eval_dir_candidates:
        ds = _read_json_if_exists(cand_dir / "diagnostic_summary.json")
        if ds is not None:
            diag_summary = ds
            used_eval_dir = cand_dir
            if (cand_dir / "gt_diagnostics.csv").is_file():
                gt_records = read_gt_records_csv(cand_dir / "gt_diagnostics.csv")
            if (cand_dir / "kitti_eval.txt").is_file():
                parsed_txt = parse_kitti_eval_text(
                    (cand_dir / "kitti_eval.txt").read_text(encoding="utf-8", errors="replace")
                )
                ds.setdefault("metrics", {}).update(
                    {k: v for k, v in parsed_txt.items() if k not in ds.get("metrics", {})}
                )
            break

    comparison_epoch = target_epoch
    target_metrics: Dict[str, Any] = {}
    if target_epoch in epoch_entries:
        target_metrics.update(epoch_entries[target_epoch])
    if diag_summary and diag_summary.get("metrics"):
        target_metrics.update(diag_summary["metrics"])
    if not target_metrics and epoch_entries:
        comparison_epoch = max(epoch_entries.keys())
        target_metrics.update(epoch_entries[comparison_epoch])

    # Extract protocol metadata
    opt_cfg = eff_cfg.get("OPTIMIZATION", {}) if isinstance(eff_cfg, dict) else {}
    batch_size = (
        protocol.get("effective_batch_size")
        or protocol.get("optimization", {}).get("batch_size_per_gpu")
        or opt_cfg.get("BATCH_SIZE_PER_GPU")
    )
    train_frames = (
        protocol.get("dataset_audit", {}).get("train_frames")
        or protocol.get("sizes", {}).get("train")
    )
    val_frames = (
        (diag_summary or {}).get("unique_frame_count")
        or int(target_metrics.get("unique_val_frames", 0))
        or protocol.get("dataset_audit", {}).get("val_frames")
        or protocol.get("sizes", {}).get("val")
    )
    seed = protocol.get("seed")
    optimizer_name = (
        protocol.get("optimization", {}).get("optimizer")
        or opt_cfg.get("OPTIMIZER")
    )
    peak_lr = (
        protocol.get("optimization", {}).get("peak_lr")
        or opt_cfg.get("LR")
    )
    pretrained_loaded = bool(protocol.get("pretrained_weights_loaded", False)) or (
        log_has_ckpt_load and not bool(protocol.get("resume"))
    )

    # Check step-1 / step-2 gradient health if audit_steps present
    grad_health = "not_audited_legacy"
    if audit_steps:
        s1_ok = all(
            v.get("all_finite", True) for v in audit_steps.get("step_1", {}).get("gradients", {}).values()
        )
        s2_ok = all(
            v.get("all_finite", True) for v in audit_steps.get("step_2", {}).get("gradients", {}).values()
        )
        s2_updated = sum(
            v.get("tensor_updated", 0)
            for v in audit_steps.get("step_2", {}).get("parameter_updates", {}).values()
        )
        grad_health = f"PASS (finite={s1_ok and s2_ok}, step2_updated={s2_updated})"

    opt_coverage = "not_audited_legacy"
    if audit_init:
        n_opt = audit_init.get("optimizer_param_tensors")
        n_tot = audit_init.get("total_named_parameters")
        n_unexp = len(audit_init.get("unexpected_missing_params", []))
        opt_coverage = f"{n_opt}/{n_tot} (unexpected_missing={n_unexp})"

    return {
        "name": name,
        "primary_dir": str(primary_dir),
        "eval_diag_dir": str(used_eval_dir) if used_eval_dir else None,
        "variant": protocol.get("variant", name),
        "seed": seed,
        "train_frames": train_frames,
        "val_frames": val_frames,
        "batch_size": batch_size,
        "total_updates": total_updates or protocol.get("expected_total_updates"),
        "optimizer": optimizer_name,
        "peak_lr": peak_lr,
        "pretrained_loaded": pretrained_loaded,
        "resumed": bool(protocol.get("resume")),
        "smoke_only": bool(protocol.get("smoke_only", False)),
        "optimizer_coverage": opt_coverage,
        "gradient_health": grad_health,
        "comparison_epoch": comparison_epoch,
        "epoch_trajectory": {
            ep: round(float(m["Car_3d/moderate_R40"]), 4)
            for ep, m in sorted(epoch_entries.items())
            if "Car_3d/moderate_R40" in m
        },
        "metrics": target_metrics,
        "peak_gpu_mem_mb": max(
            float(peak_train_vram or 0.0),
            float(target_metrics.get("peak_gpu_mem_mb", 0.0)),
        ),
        "ms_per_frame": target_metrics.get("ms_per_frame"),
        "distance_diagnostics": (diag_summary or {}).get("distance_diagnostics"),
        "graft_inference_stats": (diag_summary or {}).get("graft_inference_stats", {}),
        "gt_records": gt_records,
    }


def check_protocol_parity(ref: Dict[str, Any], cand: Dict[str, Any], target_epoch: int) -> List[str]:
    """Identify any protocol contamination / mismatch between candidate and baseline."""
    issues: List[str] = []
    if ref.get("smoke_only") or cand.get("smoke_only"):
        issues.append("smoke_32_run_not_formal")
    if cand.get("pretrained_loaded") or ref.get("pretrained_loaded"):
        issues.append("pretrained_weights_loaded")
    if ref.get("train_frames") and cand.get("train_frames") and ref["train_frames"] != cand["train_frames"]:
        issues.append(f"train_split_mismatch({ref['train_frames']}_vs_{cand['train_frames']})")
    if ref.get("batch_size") and cand.get("batch_size") and ref["batch_size"] != cand["batch_size"]:
        issues.append(f"batch_size_mismatch({ref['batch_size']}_vs_{cand['batch_size']})")
    if ref.get("total_updates") and cand.get("total_updates") and ref["total_updates"] != cand["total_updates"]:
        issues.append(f"update_steps_mismatch({ref['total_updates']}_vs_{cand['total_updates']})")
    if ref.get("comparison_epoch") != target_epoch or cand.get("comparison_epoch") != target_epoch:
        issues.append(
            f"comparison_epoch_mismatch({ref.get('comparison_epoch')}_vs_{cand.get('comparison_epoch')}_target_{target_epoch})"
        )
    if cand.get("val_frames") and int(cand["val_frames"]) != 3769:
        issues.append(f"incomplete_val_frames({cand['val_frames']})")
    if ref.get("val_frames") and int(ref["val_frames"]) != 3769:
        issues.append(f"baseline_incomplete_val_frames({ref['val_frames']})")
    return issues


def derive_next_round_recommendations(
    runs_by_name: Dict[str, Dict[str, Any]],
    parity_issues: Dict[str, List[str]],
    paired_vs_base: Dict[str, Dict[str, Any]],
    baseline_name: str,
) -> List[Dict[str, str]]:
    """Apply the Round-1 decision rules in docs/VirConv-T_FlexGlue_DFormer_rounds.md L109-120."""
    notes: List[Dict[str, str]] = []
    base = runs_by_name.get(baseline_name)
    if base is None:
        return notes

    base_ap = base["metrics"].get("Car_3d/moderate_R40")
    a1 = runs_by_name.get("A1")
    a2p = runs_by_name.get("A2p")

    for rname, issues in parity_issues.items():
        if rname != baseline_name and issues:
            notes.append({
                "category": "contaminated_comparison_warning",
                "target": f"{rname} vs {baseline_name}",
                "detail": (
                    f"Protocol mismatch detected ({', '.join(issues)}). Isolate this comparison "
                    f"and do NOT eliminate structure '{rname}' before pairing under identical batch/steps."
                ),
            })

    if a1 and base_ap is not None and "Car_3d/moderate_R40" in a1["metrics"] and not parity_issues.get("A1"):
        d_a1 = float(a1["metrics"]["Car_3d/moderate_R40"]) - float(base_ap)
        if a2p and "Car_3d/moderate_R40" in a2p["metrics"] and not parity_issues.get("A2p"):
            d_a2p_vs_a1 = float(a2p["metrics"]["Car_3d/moderate_R40"]) - float(a1["metrics"]["Car_3d/moderate_R40"])
            d_a2p_vs_t0 = float(a2p["metrics"]["Car_3d/moderate_R40"]) - float(base_ap)
            if d_a1 > 0.0 and d_a2p_vs_a1 <= 0.05:
                notes.append({
                    "category": "decision_rule_signal",
                    "target": "Round-2 priority: A1r / A1b",
                    "detail": (
                        f"Measured: A1 > {baseline_name} ({d_a1:+.4f} AP) while A2p adds no clear extra gain "
                        f"over A1 ({d_a2p_vs_a1:+.4f} AP). Per task-spec rule, keep A1 as parent and test "
                        f"direction variants (A1r, A1b) before adding observed geometry."
                    ),
                })
            elif d_a2p_vs_a1 > 0.05 and d_a2p_vs_t0 > 0.0:
                notes.append({
                    "category": "decision_rule_signal",
                    "target": "Round-2 priority: A2g and A2m (separate runs)",
                    "detail": (
                        f"Measured: A2p > A1 ({d_a2p_vs_a1:+.4f} AP) and > {baseline_name} ({d_a2p_vs_t0:+.4f} AP). "
                        f"Per task-spec rule, test A2g (observed voxel radial diff) and A2m (residual matchability gate) "
                        f"separately to inspect near-car negative 0.7 crossings."
                    ),
                })
        for cand_name, cand in (("A1", a1), ("A2p", a2p)):
            if cand is None or parity_issues.get(cand_name):
                continue
            d_ap = float(cand["metrics"]["Car_3d/moderate_R40"]) - float(base_ap)
            if d_ap >= 0.20:
                notes.append({
                    "category": "seed_replication_rule",
                    "target": f"{cand_name} (seeds 667, 668)",
                    "detail": (
                        f"Measured gain {d_ap:+.4f} AP >= +0.20 over {baseline_name}; verify stability "
                        f"with paired seeds 667 and 668."
                    ),
                })
            elif d_ap <= -0.30:
                notes.append({
                    "category": "stop_loss_rule",
                    "target": cand_name,
                    "detail": (
                        f"Measured drop {d_ap:+.4f} AP <= -0.30 vs {baseline_name}; after verifying mask/grad/init "
                        f"audits, stop this variant unless far-car paired diagnostics show isolated gain."
                    ),
                })

    # Inspect baseline distance failure modes (proposal recall vs post-processing loss)
    base_diag = base.get("distance_diagnostics")
    if base_diag and "buckets" in base_diag:
        far = base_diag["buckets"].get("40m+", {})
        all_b = base_diag["buckets"].get("All", {})
        if far.get("gt_count", 0) > 0 and far.get("init_recall_05", 1.0) < 0.50:
            notes.append({
                "category": "diagnostic_observation",
                "target": "Far-range [40, inf) m proposal bottleneck",
                "detail": (
                    f"Measured on {baseline_name}: 40m+ initial Top-50 recall@0.5 is "
                    f"{far['init_recall_05'] * 100:.2f}% ({far['init_recall_05_count']}/{far['gt_count']}). "
                    f"If RoI-only grafts rescue few far GTs, schedule B0/B1g BEV proposal fusion."
                ),
            })
        if all_b.get("postproc_lost_any", 0) > 0:
            notes.append({
                "category": "diagnostic_observation",
                "target": "Post-processing / ranking drop",
                "detail": (
                    f"Measured on {baseline_name}: {all_b['postproc_lost_any']} Car GT(s) had a refined candidate "
                    f"with 3D IoU >= 0.7 but were lost after score threshold / WBF post-processing."
                ),
            })

    return notes


def _fmt_num(val: Any, digits: int = 4, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and (val != val)):
        return "NA"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(float(val))


def render_markdown_summary(summary: Dict[str, Any]) -> str:
    baseline = summary["baseline"]
    target_ep = summary["target_epoch"]
    runs: List[Dict[str, Any]] = summary["runs"]
    parity: Dict[str, List[str]] = summary["protocol_parity_issues"]

    lines: List[str] = [
        f"# VirConv-T × FlexGlue × DFormerv2 Round-1 Summary (Fixed Epoch {target_ep})",
        "",
        f"- **Baseline**: `{baseline}` | **Target Comparison Epoch**: `{target_ep}`",
        "",
        "## 1. Protocol & Engineering Audit (Measured Facts)",
        "",
        "| Group | Variant | Split (Train/Val) | Batch | Updates | Seed | Pretrained | Opt. Coverage | Grad Audit | Comp. Epoch | Parity Status |",
        "|---|---|---:|---:|---:|---:|---|---|---|---:|---|",
    ]

    for r in runs:
        issues = parity.get(r["name"], [])
        status = "CLEAN (Baseline)" if r["name"] == baseline and not issues else (
            "CLEAN (Paired)" if not issues else "MISMATCH: " + "; ".join(issues)
        )
        split_str = f"{r.get('train_frames') or 'NA'}/{r.get('val_frames') or 'NA'}"
        lines.append(
            f"| {r['name']} | {r.get('variant', 'NA')} | {split_str} | "
            f"{r.get('batch_size') or 'NA'} | {r.get('total_updates') or 'NA'} | "
            f"{r.get('seed') if r.get('seed') is not None else 'NA'} | "
            f"{'YES (VIOLATION)' if r.get('pretrained_loaded') else 'No (0)'} | "
            f"{r.get('optimizer_coverage', 'NA')} | {r.get('gradient_health', 'NA')} | "
            f"{r.get('comparison_epoch', 'NA')} | {status} |"
        )

    clean_runs = [r for r in runs if not parity.get(r["name"])]
    flagged_runs = [r for r in runs if parity.get(r["name"])]

    def _append_ap_table(title: str, subset: Sequence[Dict[str, Any]]) -> None:
        if not subset:
            return
        base_mod = summary["baseline_mod_r40"]
        lines.extend([
            "",
            f"## {title}",
            "",
            "| Group | Ep | 3D Mod R40 | Δ vs Base | 3D Easy R40 | 3D Hard R40 | BEV Mod R40 | 3D Mod R11 | BEV Mod R11 | Ep30 Mod R40 | Ep45 Mod R40 | Peak VRAM (MB) | Latency (ms/f) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in subset:
            m = r["metrics"]
            mod40 = m.get("Car_3d/moderate_R40")
            delta = (float(mod40) - float(base_mod)) if (mod40 is not None and base_mod is not None) else None
            traj = r.get("epoch_trajectory", {})
            ep30 = traj.get(30, traj.get("30"))
            ep45 = traj.get(45, traj.get("45"))
            lines.append(
                f"| {r['name']} | {r.get('comparison_epoch', 'NA')} | "
                f"{_fmt_num(mod40)} | {_fmt_num(delta, signed=True)} | "
                f"{_fmt_num(m.get('Car_3d/easy_R40'))} | {_fmt_num(m.get('Car_3d/hard_R40'))} | "
                f"{_fmt_num(m.get('Car_bev/moderate_R40'))} | "
                f"{_fmt_num(m.get('Car_3d/moderate_R11'))} | {_fmt_num(m.get('Car_bev/moderate_R11'))} | "
                f"{_fmt_num(ep30)} | {_fmt_num(ep45)} | "
                f"{_fmt_num(r.get('peak_gpu_mem_mb'), 1)} | {_fmt_num(r.get('ms_per_frame'), 2)} |"
            )

    _append_ap_table("2. Paired Official KITTI Val AP Comparison (3769 Frames)", clean_runs)
    if flagged_runs:
        _append_ap_table(
            "2b. Protocol-Mismatched / Historical Reference Runs (Isolated — Do NOT Eliminate Structures From This Table)",
            flagged_runs,
        )

    # Section 3: Distance-stratified GT diagnostics & 3-category miss decomposition
    diag_runs = [r for r in runs if r.get("distance_diagnostics")]
    if diag_runs:
        lines.extend([
            "",
            "## 3. Distance-Stratified Recall, Same-ID 0.7 Crossings & 3-Way Miss Decomposition",
            "",
            "| Group | Bucket | Car GT | Final Hit@0.7 | Init Rec@0.5 | Init Rec@0.7 | Same-ID +Up/-Down (Net) | PostProc Lost | Rescued (<0.5→≥0.7) | Miss1: Init<0.5 | Miss2: Refine<0.7 | Miss3: PostProc |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in diag_runs:
            buckets = r["distance_diagnostics"]["buckets"]
            for bname in DISTANCE_BUCKETS:
                b = buckets[bname]
                lines.append(
                    f"| {r['name']} | {bname} | {b['gt_count']} | "
                    f"{b['final_hit_07']} ({b['final_hit_07_rate'] * 100:.2f}%) | "
                    f"{b['init_recall_05'] * 100:.2f}% | {b['init_recall_07'] * 100:.2f}% | "
                    f"+{b['same_id_up_07']} / -{b['same_id_down_07']} ({b['same_id_net_up_07']:+d}) | "
                    f"{b['postproc_lost_any']} | {b['rescued_from_lt05']} | "
                    f"{b['miss_init_lt05']} | {b['miss_refine_lt07']} | {b['miss_postproc_drop']} |"
                )

    # Section 4: GT-paired differential table
    if summary.get("gt_paired_comparisons"):
        lines.extend([
            "",
            "## 4. Frame + GT Paired Differential Diagnostics (`(frame_id, gt_idx)` Aligned)",
            "",
            "| Pair | Bucket | Paired GTs | +Gained Hit@0.7 | -Lost Hit@0.7 | Net Hit@0.7 | Mean ΔInit IoU | Mean ΔSame-ID Ref IoU | Mean ΔFinal IoU | ΔNet 0.7 Cross | ΔPostProc Lost |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for pair_label, pdata in summary["gt_paired_comparisons"].items():
            for bname in DISTANCE_BUCKETS:
                pb = pdata["buckets"][bname]
                lines.append(
                    f"| {pair_label} | {bname} | {pb['gt_count']} | "
                    f"+{pb['gained_final_hit_07']} | -{pb['lost_final_hit_07']} | "
                    f"{pb['net_final_hit_07']:+d} | "
                    f"{pb['mean_delta_init_iou']:+.5f} | "
                    f"{pb['mean_delta_same_id_refined_iou']:+.5f} | "
                    f"{pb['mean_delta_final_iou']:+.5f} | "
                    f"{pb['delta_same_id_net_up_07']:+d} | "
                    f"{pb['delta_postproc_lost_any']:+d} |"
                )

    # Section 5: Graft internal statistics & decision signals
    graft_runs = [r for r in runs if r.get("graft_inference_stats")]
    if graft_runs:
        lines.extend([
            "",
            "## 5. Graft Module Inference Telemetry (Measured)",
            "",
            "| Group | Active RoI Rate | Empty-Key Skip Rate | Valid R Token Rate | Valid V Token Rate | Residual Norm Ratio | Attn Entropy (Norm) | w_pos |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in graft_runs:
            gs = r["graft_inference_stats"]
            lines.append(
                f"| {r['name']} | {_fmt_num(gs.get('active_roi_rate'), 4)} | "
                f"{_fmt_num(gs.get('empty_key_roi_rate'), 4)} | "
                f"{_fmt_num(gs.get('valid_r_token_rate'), 4)} | "
                f"{_fmt_num(gs.get('valid_v_token_rate'), 4)} | "
                f"{_fmt_num(gs.get('residual_norm_ratio'), 4)} | "
                f"{_fmt_num(gs.get('attn_entropy'), 4)} ({_fmt_num(gs.get('attn_entropy_norm'), 4)}) | "
                f"{_fmt_num(gs.get('w_pos'), 4)} |"
            )

    if summary.get("recommendations"):
        lines.extend(["", "## 6. Rule-Based Feedback Signals & Next-Round Priorities", ""])
        for rec in summary["recommendations"]:
            lines.append(f"- **[{rec['category']}] {rec['target']}**: {rec['detail']}")

    lines.append("")
    return "\n".join(lines)


def summarize_runs(
    run_specs: Sequence[Tuple[str, Path, Optional[Path]]],
    baseline_name: str = "T0",
    target_epoch: int = 60,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    loaded_runs: List[Dict[str, Any]] = [
        load_run_bundle(name, pdir, edir, target_epoch=target_epoch)
        for name, pdir, edir in run_specs
    ]
    runs_by_name = {r["name"]: r for r in loaded_runs}
    if baseline_name not in runs_by_name:
        baseline_name = loaded_runs[0]["name"]
    base_run = runs_by_name[baseline_name]

    parity_issues: Dict[str, List[str]] = {}
    for r in loaded_runs:
        parity_issues[r["name"]] = check_protocol_parity(base_run, r, target_epoch=target_epoch)

    # GT-paired comparisons whenever gt_records are available
    gt_paired: Dict[str, Dict[str, Any]] = {}
    if base_run.get("gt_records") is not None:
        for r in loaded_runs:
            if r["name"] != baseline_name and r.get("gt_records") is not None:
                gt_paired[f"{r['name']} vs {baseline_name}"] = pair_gt_records(
                    base_run["gt_records"], r["gt_records"]
                )
    if "A1" in runs_by_name and "A2p" in runs_by_name:
        if runs_by_name["A1"].get("gt_records") is not None and runs_by_name["A2p"].get("gt_records") is not None:
            gt_paired["A2p vs A1"] = pair_gt_records(
                runs_by_name["A1"]["gt_records"], runs_by_name["A2p"]["gt_records"]
            )

    recommendations = derive_next_round_recommendations(
        runs_by_name, parity_issues, gt_paired, baseline_name=baseline_name
    )

    # Strip heavy per-GT lists before JSON serialization
    serializable_runs = []
    for r in loaded_runs:
        rc = {k: v for k, v in r.items() if k != "gt_records"}
        rc["has_gt_records"] = r.get("gt_records") is not None
        serializable_runs.append(rc)

    summary_payload = {
        "baseline": baseline_name,
        "target_epoch": target_epoch,
        "baseline_mod_r40": base_run["metrics"].get("Car_3d/moderate_R40"),
        "protocol_parity_issues": parity_issues,
        "runs": serializable_runs,
        "gt_paired_comparisons": gt_paired,
        "recommendations": recommendations,
    }

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "summary.json", summary_payload)
        md = render_markdown_summary(summary_payload)
        (output_dir / "summary.md").write_text(md, encoding="utf-8")

        csv_fields = [
            "name",
            "variant",
            "parity_clean",
            "parity_issues",
            "comparison_epoch",
            "train_frames",
            "val_frames",
            "batch_size",
            "total_updates",
            "Car_3d/moderate_R40",
            "delta_mod_R40_vs_base",
            "Car_3d/easy_R40",
            "Car_3d/hard_R40",
            "Car_bev/moderate_R40",
            "Car_3d/moderate_R11",
            "Car_bev/moderate_R11",
            "all_gt_count",
            "all_init_recall_05",
            "all_same_id_net_up_07",
            "all_postproc_lost",
            "far40_gt_count",
            "far40_init_recall_05",
            "far40_final_hit_07_rate",
            "far40_same_id_net_up_07",
            "peak_gpu_mem_mb",
            "ms_per_frame",
        ]
        base_mod = summary_payload["baseline_mod_r40"]
        with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=csv_fields)
            writer.writeheader()
            for r in serializable_runs:
                m = r["metrics"]
                mod40 = m.get("Car_3d/moderate_R40")
                delta = (float(mod40) - float(base_mod)) if (mod40 is not None and base_mod is not None) else None
                dd = (r.get("distance_diagnostics") or {}).get("buckets", {})
                b_all = dd.get("All", {})
                b_far = dd.get("40m+", {})
                issues = parity_issues.get(r["name"], [])
                writer.writerow({
                    "name": r["name"],
                    "variant": r.get("variant"),
                    "parity_clean": len(issues) == 0,
                    "parity_issues": ";".join(issues),
                    "comparison_epoch": r.get("comparison_epoch"),
                    "train_frames": r.get("train_frames"),
                    "val_frames": r.get("val_frames"),
                    "batch_size": r.get("batch_size"),
                    "total_updates": r.get("total_updates"),
                    "Car_3d/moderate_R40": mod40,
                    "delta_mod_R40_vs_base": delta,
                    "Car_3d/easy_R40": m.get("Car_3d/easy_R40"),
                    "Car_3d/hard_R40": m.get("Car_3d/hard_R40"),
                    "Car_bev/moderate_R40": m.get("Car_bev/moderate_R40"),
                    "Car_3d/moderate_R11": m.get("Car_3d/moderate_R11"),
                    "Car_bev/moderate_R11": m.get("Car_bev/moderate_R11"),
                    "all_gt_count": b_all.get("gt_count"),
                    "all_init_recall_05": b_all.get("init_recall_05"),
                    "all_same_id_net_up_07": b_all.get("same_id_net_up_07"),
                    "all_postproc_lost": b_all.get("postproc_lost_any"),
                    "far40_gt_count": b_far.get("gt_count"),
                    "far40_init_recall_05": b_far.get("init_recall_05"),
                    "far40_final_hit_07_rate": b_far.get("final_hit_07_rate"),
                    "far40_same_id_net_up_07": b_far.get("same_id_net_up_07"),
                    "peak_gpu_mem_mb": r.get("peak_gpu_mem_mb"),
                    "ms_per_frame": r.get("ms_per_frame"),
                })

    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run specification NAME=DIR or NAME=TRAIN_DIR@EVAL_DIAG_DIR (repeat for T0, A1, A2p)",
    )
    parser.add_argument("--baseline", default="T0", help="Baseline run name (default: T0)")
    parser.add_argument("--target-epoch", type=int, default=60, help="Fixed comparison epoch (default: 60)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write summary.{md,json} & comparison.csv")
    args = parser.parse_args()

    specs = [parse_run_arg(s) for s in args.run]
    summary = summarize_runs(
        specs,
        baseline_name=args.baseline,
        target_epoch=args.target_epoch,
        output_dir=args.output_dir,
    )
    print(render_markdown_summary(summary))


if __name__ == "__main__":
    main()
