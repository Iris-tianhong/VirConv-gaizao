"""Results aggregator, unrounded Epoch-65 ranking, and winner single-factor ablation generator.

Implements §6, §7, and §8.4 of `docs/VirConvT_主干替换提示词_Seed666.md`:
1. Collects status and official Car **3D AP_R40 IoU 0.70** metrics (`60 轮 Mod.`, `65 轮 Easy/Mod./Hard`),
   `RPN / Refined Recall@0.7`, peak VRAM, and batch=1 latency across `ENC_E3`, `ENC_E4`, `ENC_E5`,
   `ENC_BASE`, and any completed winner ablation runs.
2. Ranks candidates strictly by unrounded Epoch-65 Moderate AP_R40 (tie-breakers: Hard, Easy, latency)
   ONLY when all three candidates (`ENC_E3`, `ENC_E4`, `ENC_E5`) have finished under the same protocol;
   otherwise marks ranking as provisional and refuses to trigger premature ablation splitting.
3. Supports `--generate-winner-ablations` once all three candidates complete, emitting ONLY the two
   single-factor YAML configs (`<WINNER>_A` / `<WINNER>_B`, e.g. `E3_LSK.yaml` and `E3_PT.yaml`)
   for the #1 candidate.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


CANDIDATE_IDS = ("ENC_E3", "ENC_E4", "ENC_E5")
ALL_DEFAULT_IDS = ("ENC_E3", "ENC_E4", "ENC_E5", "ENC_BASE")


def _fmt_num(val: Optional[float], digits: int = 2, signed: bool = False) -> str:
    if val is None:
        return "—"
    if signed:
        return f"{val:+.{digits}f}"
    return f"{val:.{digits}f}"


def _read_group_record(out_root: Path, gid: str) -> Dict[str, Any]:
    run_dir = out_root / f"{gid}_s666"
    short_dir = out_root / f"short_test_{gid}"
    rec: Dict[str, Any] = {
        "group_id": gid,
        "status": "待运行",
        "ep60_mod": None,
        "ep65_easy": None,
        "ep65_mod": None,
        "ep65_hard": None,
        "rpn_recall_07": None,
        "refined_recall_07": None,
        "peak_vram_mb": None,
        "latency_ms": None,
        "run_dir": run_dir.as_posix(),
    }

    if (short_dir / "short_test_report.json").is_file():
        rec["status"] = "短测通过"

    status_p = run_dir / "status.json"
    if status_p.is_file():
        st = json.loads(status_p.read_text(encoding="utf-8")).get("status", "")
        status_map = {
            "initializing": "正式训练中",
            "training": "正式训练中",
            "evaluated": "已评估",
            "blocked": "受阻",
        }
        rec["status"] = status_map.get(st, st or rec["status"])

    summary_p = run_dir / "summary_metrics.json"
    if summary_p.is_file():
        s = json.loads(summary_p.read_text(encoding="utf-8"))
        ep60 = s.get("epoch_60") or {}
        ep65 = s.get("epoch_65") or {}
        if ep60.get("car_3d_ap_r40_iou070"):
            rec["ep60_mod"] = float(ep60["car_3d_ap_r40_iou070"]["moderate"])
        if ep65.get("car_3d_ap_r40_iou070"):
            c65 = ep65["car_3d_ap_r40_iou070"]
            rec["ep65_easy"] = float(c65["easy"])
            rec["ep65_mod"] = float(c65["moderate"])
            rec["ep65_hard"] = float(c65["hard"])
            rec["rpn_recall_07"] = float(ep65.get("rpn_recall_07", 0.0)) * 100.0
            rec["refined_recall_07"] = float(ep65.get("refined_recall_07", 0.0)) * 100.0
            rec["peak_vram_mb"] = float(ep65.get("eval_peak_allocated_mb", 0.0))
            lat = ep65.get("batch1_latency") or {}
            if lat.get("measured"):
                rec["latency_ms"] = float(lat["mean_ms"])
            rec["status"] = "已评估"

    # Also read peak training VRAM from epochs.jsonl if larger than eval VRAM
    ep_jsonl = run_dir / "epochs.jsonl"
    if ep_jsonl.is_file():
        max_vram = rec["peak_vram_mb"] or 0.0
        for line in ep_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            max_vram = max(max_vram, float(row.get("peak_allocated_mb", 0.0)))
        if max_vram > 0:
            rec["peak_vram_mb"] = max_vram

    return rec


def generate_e3_ablation_configs(cfg_dir: Path) -> List[Path]:
    """Generate `E3_LSK.yaml` (A) and `E3_PT.yaml` (B) from `ENC_E3.yaml` when E3 is #1."""
    src = (cfg_dir / "ENC_E3.yaml").read_text(encoding="utf-8")
    if "USE_LSK: True" not in src or "USE_LITEPT: True" not in src:
        raise ValueError("ENC_E3.yaml missing expected USE_LSK / USE_LITEPT flags")

    # A: E3_LSK (keep S2/S3 LSK large kernels, remove S3/S4 LitePT attention, restore S4 SubMConv pair)
    lsk_text = src.replace("USE_LITEPT: True", "USE_LITEPT: False", 1)
    p_a = cfg_dir / "E3_LSK.yaml"
    p_a.write_text(lsk_text, encoding="utf-8")

    # B: E3_PT (restore S2/S3 3x3 SubMConv pairs, keep S3 LitePT Block x1 and S4 LitePT Block x2)
    pt_text = src.replace("USE_LSK: True", "USE_LSK: False", 1)
    p_b = cfg_dir / "E3_PT.yaml"
    p_b.write_text(pt_text, encoding="utf-8")
    return [p_a, p_b]


def main():
    parser = argparse.ArgumentParser(description="Summarize Seed-666 VirConv-T encoder results & rank Epoch-65 Mod.")
    parser.add_argument("--out-root", type=Path, default=Path("output/enc_mini_s666"))
    parser.add_argument("--cfg-dir", type=Path, default=Path("tools/cfgs/models/kitti/enc_mini_s666"))
    parser.add_argument("--extra-groups", nargs="*", default=[])
    parser.add_argument(
        "--generate-winner-ablations",
        action="store_true",
        help="Generate A/B single-factor configs ONLY if ENC_E3, ENC_E4, ENC_E5 are all evaluated",
    )
    args = parser.parse_args()

    group_ids = list(ALL_DEFAULT_IDS) + [g for g in args.extra_groups if g not in ALL_DEFAULT_IDS]
    records = {gid: _read_group_record(args.out_root, gid) for gid in group_ids}
    if records["ENC_BASE"]["status"] == "待运行":
        records["ENC_BASE"]["status"] = "待核对"

    base_mod = records["ENC_BASE"]["ep65_mod"]

    # Check whether all 3 candidates have completed
    completed_cands = [records[c] for c in CANDIDATE_IDS if records[c]["ep65_mod"] is not None]
    all_three_done = len(completed_cands) == len(CANDIDATE_IDS)

    ranked_cands = sorted(
        completed_cands,
        key=lambda r: (
            r["ep65_mod"],
            r["ep65_hard"] if r["ep65_hard"] is not None else -1.0,
            r["ep65_easy"] if r["ep65_easy"] is not None else -1.0,
            -(r["latency_ms"] if r["latency_ms"] is not None else 1e9),
        ),
        reverse=True,
    )
    winner_id = ranked_cands[0]["group_id"] if all_three_done else None

    generated_cfgs: List[str] = []
    if args.generate_winner_ablations:
        if not all_three_done:
            missing = [c for c in CANDIDATE_IDS if records[c]["ep65_mod"] is None]
            raise RuntimeError(
                f"Cannot trigger winner ablation split before all 3 candidates finish (§7)! Missing: {missing}"
            )
        if winner_id == "ENC_E3":
            generated_cfgs = [p.as_posix() for p in generate_e3_ablation_configs(args.cfg_dir)]
        else:
            raise NotImplementedError(f"Ablation config generator for winner {winner_id} will be activated with {winner_id}")

    lines = [
        "# VirConv-T 编码器替换实验结果汇总（KITTI-mini · Car · Seed 666 · 60+5）",
        "",
        "| ID | 状态 | 60 轮 Mod. | 65 轮 Easy | 65 轮 Mod. | 65 轮 Hard | ΔMod. vs BASE | RPN / 精修 Recall@0.7 | 峰值显存 | 延迟 (bs=1) |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for gid in group_ids:
        r = records[gid]
        delta = (r["ep65_mod"] - base_mod) if (r["ep65_mod"] is not None and base_mod is not None) else None
        recall_str = (
            f"{r['rpn_recall_07']:.2f}% / {r['refined_recall_07']:.2f}%"
            if r["rpn_recall_07"] is not None and r["refined_recall_07"] is not None
            else "—"
        )
        vram_str = f"{r['peak_vram_mb']:.0f} MB" if r["peak_vram_mb"] is not None else "—"
        lat_str = f"{r['latency_ms']:.1f} ms" if r["latency_ms"] is not None else "—"
        lines.append(
            f"| {gid} | {r['status']} | {_fmt_num(r['ep60_mod'], 4)} | {_fmt_num(r['ep65_easy'], 4)} | "
            f"{_fmt_num(r['ep65_mod'], 4)} | {_fmt_num(r['ep65_hard'], 4)} | {_fmt_num(delta, 4, signed=True)} | "
            f"{recall_str} | {vram_str} | {lat_str} |"
        )

    lines.append("")
    if all_three_done:
        lines.append(f"- **三组候选已完成同协议验证**，按第 65 轮未四舍五入 Moderate AP_R40 排名第一：`{winner_id}`。")
    else:
        done_names = [r["group_id"] for r in ranked_cands]
        pend_names = [c for c in CANDIDATE_IDS if records[c]["ep65_mod"] is None]
        lines.append(
            f"- **当前为临时队列状态**（已完成：{done_names or '无'}；待完成：{pend_names}），按协议暂不触发优胜组拆分消融。"
        )

    md_text = "\n".join(lines) + "\n"
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "summary_table.md").write_text(md_text, encoding="utf-8")
    (args.out_root / "summary_table.json").write_text(
        json.dumps(
            {
                "all_three_candidates_completed": all_three_done,
                "winner_id": winner_id,
                "provisional_ranking": [r["group_id"] for r in ranked_cands],
                "generated_ablation_configs": generated_cfgs,
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(md_text)


if __name__ == "__main__":
    main()
