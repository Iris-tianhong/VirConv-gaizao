"""Pure-Python / NumPy evaluation parser and GT-level diagnostics for Round-1 (T0 / A1 / A2p).

Depends only on Python standard library and NumPy so it runs identically on local CPU
and GPU servers.

Implements:
1. Official KITTI R40 + R11 text parser (extracts both R40 and R11 3D/BEV/BBox/AOS
   at 0.70 and 0.50 IoU thresholds, including historical train.log / 结果.txt parsing).
2. Distance-stratified Car GT diagnostics in original LiDAR XY plane:
   [0, 20), [20, 40), [40, inf) m + All, excluding zero-padded GT slots.
3. Initial Top-50 proposal recall (>=0.5, >=0.7), same-initial-best-proposal-ID
   0.7 IoU upward/downward/net crossings after refinement, post-processing drop count,
   rescued-from-<0.5 count, and 3-category mutually-exclusive miss decomposition.
4. Frame + GT-index paired differential comparison across independent trainings.
"""

import csv
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


DISTANCE_BUCKETS: Tuple[str, ...] = ("All", "0-20m", "20-40m", "40m+")

KITTI_HEADER_RE = re.compile(
    r"([A-Za-z_]+)\s+(AP(?:_R40)?)@([0-9.]+),\s*([0-9.]+),\s*([0-9.]+):"
)
KITTI_ROW_RE = re.compile(
    r"^\s*(bbox|bev|3d|aos)\s+AP:\s*([-0-9.]+),\s*([-0-9.]+),\s*([-0-9.]+)"
)
EPOCH_PERF_RE = re.compile(r"Performance of EPOCH\s+(\d+)")


def distance_bucket_of(dist_xy: float) -> str:
    if dist_xy < 20.0:
        return "0-20m"
    if dist_xy < 40.0:
        return "20-40m"
    return "40m+"


def parse_kitti_eval_text(text: str) -> Dict[str, float]:
    """Parse KITTI get_official_eval_result text into R40 and R11 metric keys."""
    metrics: Dict[str, float] = {}
    cur_cls: Optional[str] = None
    cur_tag: Optional[str] = None  # 'R40' or 'R11'
    cur_iou_tag: Optional[str] = None  # '' for 0.70, '_05' for 0.50

    mod_map = {
        "3d": "3d",
        "bev": "bev",
        "bbox": "image",
        "aos": "aos",
    }

    for raw_line in text.splitlines():
        line = raw_line.strip()
        m_hdr = KITTI_HEADER_RE.search(line)
        if m_hdr:
            cur_cls = m_hdr.group(1)
            ap_kind = m_hdr.group(2)
            iou_3d = float(m_hdr.group(4))
            cur_tag = "R40" if ap_kind == "AP_R40" else "R11"
            if abs(iou_3d - 0.70) < 1e-3:
                cur_iou_tag = ""
            elif abs(iou_3d - 0.50) < 1e-3:
                cur_iou_tag = "_05"
            else:
                cur_iou_tag = f"_{int(round(iou_3d * 100)):02d}"
            continue

        if cur_cls is not None and cur_tag is not None and cur_iou_tag is not None:
            m_row = KITTI_ROW_RE.match(line)
            if m_row:
                modality = mod_map[m_row.group(1)]
                easy, mod, hard = (
                    float(m_row.group(2)),
                    float(m_row.group(3)),
                    float(m_row.group(4)),
                )
                prefix = f"{cur_cls}_{modality}{cur_iou_tag}"
                metrics[f"{prefix}/easy_{cur_tag}"] = easy
                metrics[f"{prefix}/moderate_{cur_tag}"] = mod
                metrics[f"{prefix}/hard_{cur_tag}"] = hard
                # Also populate standard OpenPCDet R11 keys without suffix when IoU=0.70
                if cur_tag == "R11" and cur_iou_tag == "":
                    metrics[f"{prefix}/easy"] = easy
                    metrics[f"{prefix}/moderate"] = mod
                    metrics[f"{prefix}/hard"] = hard

    return metrics


def parse_all_epochs_from_log_text(log_text: str) -> Dict[int, Dict[str, float]]:
    """Extract per-epoch KITTI R40 + R11 + recall metrics from a training/eval log file."""
    epochs: Dict[int, Dict[str, float]] = {}
    chunks = EPOCH_PERF_RE.split(log_text)
    # chunks = [preamble, epoch_str_1, body_1, epoch_str_2, body_2, ...]
    recall_re = re.compile(r"recall_(roi|rcnn)_(0\.[0-9]+):\s*([0-9.]+)")
    sec_re = re.compile(r"sec_per_example:\s*([0-9.]+)\s*second")
    for idx in range(1, len(chunks) - 1, 2):
        ep = int(chunks[idx])
        body = chunks[idx + 1]
        parsed = parse_kitti_eval_text(body)
        for m_rec in recall_re.finditer(body):
            parsed[f"recall/{m_rec.group(1)}_{m_rec.group(2)}"] = float(m_rec.group(3))
        m_sec = sec_re.search(body)
        if m_sec:
            parsed["sec_per_example"] = float(m_sec.group(1))
        if parsed:
            epochs[ep] = parsed
    return epochs


def valid_gt_mask_np(gt_boxes: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-padded GT rows (dx, dy, dz > 0)."""
    arr = np.asarray(gt_boxes, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    if arr.shape[1] < 7:
        raise ValueError(f"Expected GT boxes with >=7 columns, got shape {arr.shape}")
    return (arr[:, 3] > 0.0) & (arr[:, 4] > 0.0) & (arr[:, 5] > 0.0)


def build_frame_gt_records(
    frame_id: str,
    gt_boxes_valid: np.ndarray,
    iou_init_matrix: np.ndarray,
    iou_refined_matrix: np.ndarray,
    iou_final_matrix: np.ndarray,
    valid_proposal_slot_ids: Optional[Sequence[int]] = None,
) -> List[Dict[str, Any]]:
    """Build mutually-exclusive GT diagnostic rows for one validation frame.

    Args:
        frame_id: 6-digit KITTI frame identifier string (e.g. '000001').
        gt_boxes_valid: [G, 7+] non-padded Car GT boxes in original LiDAR frame.
        iou_init_matrix: [P_valid, G] 3D IoU between valid initial proposals and GTs.
        iou_refined_matrix: [P_valid, G] 3D IoU between corresponding refined boxes
            (same row order / same proposal IDs as iou_init_matrix!) and GTs.
        iou_final_matrix: [P_final, G] 3D IoU between post-processed boxes (after
            SCORE_THRESH + WBF/NMS) and GTs.
        valid_proposal_slot_ids: optional original slot IDs [0..49] of length P_valid.
    """
    gt_boxes_valid = np.asarray(gt_boxes_valid, dtype=np.float64)
    iou_init = np.asarray(iou_init_matrix, dtype=np.float64)
    iou_ref = np.asarray(iou_refined_matrix, dtype=np.float64)
    iou_fin = np.asarray(iou_final_matrix, dtype=np.float64)

    num_gt = int(gt_boxes_valid.shape[0])
    if num_gt == 0:
        return []
    if iou_init.shape != iou_ref.shape:
        raise ValueError(
            f"{frame_id}: iou_init shape {iou_init.shape} != iou_refined shape {iou_ref.shape}"
        )
    if iou_init.ndim != 2 or iou_init.shape[1] != num_gt:
        raise ValueError(f"{frame_id}: iou_init shape {iou_init.shape} incompatible with G={num_gt}")
    if iou_fin.ndim != 2 or iou_fin.shape[1] != num_gt:
        raise ValueError(f"{frame_id}: iou_final shape {iou_fin.shape} incompatible with G={num_gt}")
    if not (np.isfinite(gt_boxes_valid[:, :7]).all() and np.isfinite(iou_init).all()
            and np.isfinite(iou_ref).all() and np.isfinite(iou_fin).all()):
        raise ValueError(f"{frame_id}: non-finite values in GT boxes or IoU matrices")

    num_valid_props = int(iou_init.shape[0])
    num_final_preds = int(iou_fin.shape[0])
    slot_ids = (
        list(range(num_valid_props))
        if valid_proposal_slot_ids is None
        else [int(x) for x in valid_proposal_slot_ids]
    )
    if len(slot_ids) != num_valid_props:
        raise ValueError(f"{frame_id}: slot_ids length {len(slot_ids)} != P_valid {num_valid_props}")

    planar_dists = np.linalg.norm(gt_boxes_valid[:, :2], axis=1)
    records: List[Dict[str, Any]] = []

    for g in range(num_gt):
        dist_m = float(planar_dists[g])
        bucket = distance_bucket_of(dist_m)

        if num_valid_props > 0:
            best_row = int(np.argmax(iou_init[:, g]))
            best_slot = int(slot_ids[best_row])
            max_init_iou = float(iou_init[best_row, g])
            same_id_ref_iou = float(iou_ref[best_row, g])
            max_ref_iou = float(np.max(iou_ref[:, g]))
        else:
            best_slot = -1
            max_init_iou = 0.0
            same_id_ref_iou = 0.0
            max_ref_iou = 0.0

        max_fin_iou = float(np.max(iou_fin[:, g])) if num_final_preds > 0 else 0.0

        init_hit_05 = max_init_iou >= 0.5
        init_hit_07 = max_init_iou >= 0.7
        up_07 = (max_init_iou < 0.7) and (same_id_ref_iou >= 0.7)
        down_07 = (max_init_iou >= 0.7) and (same_id_ref_iou < 0.7)
        final_hit_07 = max_fin_iou >= 0.7
        postproc_lost_any = (max_ref_iou >= 0.7) and (not final_hit_07)
        rescued_from_lt05 = (not init_hit_05) and final_hit_07

        # Mutually-exclusive 3-category miss decomposition on final misses (max_fin_iou < 0.7):
        # 1) miss_init_lt05: initial Top-50 IoU < 0.5 and still missed in final output
        # 2) miss_refine_lt07: had candidate (init IoU >= 0.5) but all refined boxes < 0.7
        # 3) miss_postproc_drop: had candidate (init IoU >= 0.5) and refined >= 0.7, lost in score/NMS/WBF
        if final_hit_07:
            miss_category = "hit"
        elif not init_hit_05:
            miss_category = "miss_init_lt05"
        elif max_ref_iou < 0.7:
            miss_category = "miss_refine_lt07"
        else:
            miss_category = "miss_postproc_drop"

        records.append({
            "frame_id": str(frame_id),
            "gt_idx": int(g),
            "distance_m": round(dist_m, 4),
            "bucket": bucket,
            "best_init_slot": best_slot,
            "max_init_iou": round(max_init_iou, 6),
            "same_id_refined_iou": round(same_id_ref_iou, 6),
            "max_refined_iou": round(max_ref_iou, 6),
            "max_final_iou": round(max_fin_iou, 6),
            "init_hit_05": int(init_hit_05),
            "init_hit_07": int(init_hit_07),
            "up_07": int(up_07),
            "down_07": int(down_07),
            "final_hit_07": int(final_hit_07),
            "rescued_from_lt05": int(rescued_from_lt05),
            "postproc_lost_any": int(postproc_lost_any),
            "miss_category": miss_category,
        })

    return records


def _summarize_bucket_rows(rows: Sequence[Dict[str, Any]], bucket: str) -> Dict[str, Any]:
    gt_count = len(rows)
    init_05 = sum(int(r["init_hit_05"]) for r in rows)
    init_07 = sum(int(r["init_hit_07"]) for r in rows)
    up_07 = sum(int(r["up_07"]) for r in rows)
    down_07 = sum(int(r["down_07"]) for r in rows)
    net_07 = up_07 - down_07
    final_hit = sum(int(r["final_hit_07"]) for r in rows)
    rescued = sum(int(r["rescued_from_lt05"]) for r in rows)
    postproc_lost_any = sum(int(r["postproc_lost_any"]) for r in rows)

    miss_init_lt05 = sum(1 for r in rows if r["miss_category"] == "miss_init_lt05")
    miss_refine_lt07 = sum(1 for r in rows if r["miss_category"] == "miss_refine_lt07")
    miss_postproc_drop = sum(1 for r in rows if r["miss_category"] == "miss_postproc_drop")

    if final_hit + miss_init_lt05 + miss_refine_lt07 + miss_postproc_drop != gt_count:
        raise AssertionError(
            f"Bucket {bucket} partition mismatch: hit={final_hit}, misses="
            f"{(miss_init_lt05, miss_refine_lt07, miss_postproc_drop)} vs gt_count={gt_count}"
        )

    denom = float(max(gt_count, 1))
    return {
        "bucket": bucket,
        "gt_count": gt_count,
        "final_hit_07": final_hit,
        "final_hit_07_rate": (final_hit / denom) if gt_count > 0 else 0.0,
        "init_recall_05_count": init_05,
        "init_recall_05": (init_05 / denom) if gt_count > 0 else 0.0,
        "init_recall_07_count": init_07,
        "init_recall_07": (init_07 / denom) if gt_count > 0 else 0.0,
        "same_id_up_07": up_07,
        "same_id_down_07": down_07,
        "same_id_net_up_07": net_07,
        "postproc_lost_any": postproc_lost_any,
        "rescued_from_lt05": rescued,
        "miss_total": gt_count - final_hit,
        "miss_init_lt05": miss_init_lt05,
        "miss_refine_lt07": miss_refine_lt07,
        "miss_postproc_drop": miss_postproc_drop,
    }


def aggregate_gt_records(
    records: Sequence[Dict[str, Any]],
    processed_frame_ids: Optional[Sequence[str]] = None,
    expected_frame_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Aggregate per-GT diagnostic rows across all validation frames."""
    if processed_frame_ids is not None:
        frame_list = [str(f) for f in processed_frame_ids]
        unique_frames = set(frame_list)
        if len(unique_frames) != len(frame_list):
            raise ValueError(
                f"Duplicate validation frame IDs detected: total={len(frame_list)}, unique={len(unique_frames)}"
            )
        if expected_frame_count is not None and len(unique_frames) != int(expected_frame_count):
            raise ValueError(
                f"Expected exactly {expected_frame_count} unique validation frames, got {len(unique_frames)}"
            )
        frame_count = len(unique_frames)
    else:
        frame_count = len({str(r["frame_id"]) for r in records})

    buckets_out: Dict[str, Dict[str, Any]] = {}
    for bname in DISTANCE_BUCKETS:
        sub_rows = list(records) if bname == "All" else [r for r in records if r["bucket"] == bname]
        buckets_out[bname] = _summarize_bucket_rows(sub_rows, bname)

    return {
        "unique_frame_count": frame_count,
        "total_car_gt": len(records),
        "buckets": buckets_out,
    }


def pair_gt_records(
    ref_records: Sequence[Dict[str, Any]],
    cand_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Pair two independent detector evaluations by (frame_id, gt_idx) across distance buckets."""
    ref_map = {(str(r["frame_id"]), int(r["gt_idx"])): r for r in ref_records}
    cand_map = {(str(r["frame_id"]), int(r["gt_idx"])): r for r in cand_records}

    if set(ref_map.keys()) != set(cand_map.keys()):
        only_ref = len(set(ref_map.keys()) - set(cand_map.keys()))
        only_cand = len(set(cand_map.keys()) - set(ref_map.keys()))
        raise ValueError(
            f"GT pairing key mismatch: ref={len(ref_map)}, cand={len(cand_map)}, "
            f"only_ref={only_ref}, only_cand={only_cand}"
        )

    paired_by_bucket: Dict[str, Dict[str, Any]] = {}
    sorted_keys = sorted(ref_map.keys())
    for bname in DISTANCE_BUCKETS:
        keys = [
            k for k in sorted_keys
            if bname == "All" or ref_map[k]["bucket"] == bname
        ]
        n = len(keys)
        gained_final_hit = 0
        lost_final_hit = 0
        delta_init_iou_sum = 0.0
        delta_same_id_ref_iou_sum = 0.0
        delta_final_iou_sum = 0.0
        delta_net_up_07 = 0
        delta_postproc_lost = 0

        for k in keys:
            r0 = ref_map[k]
            r1 = cand_map[k]
            if abs(float(r0["distance_m"]) - float(r1["distance_m"])) > 1e-2:
                raise ValueError(f"Distance mismatch at GT {k}: {r0['distance_m']} vs {r1['distance_m']}")
            h0, h1 = int(r0["final_hit_07"]), int(r1["final_hit_07"])
            if h0 == 0 and h1 == 1:
                gained_final_hit += 1
            elif h0 == 1 and h1 == 0:
                lost_final_hit += 1
            delta_init_iou_sum += float(r1["max_init_iou"]) - float(r0["max_init_iou"])
            delta_same_id_ref_iou_sum += float(r1["same_id_refined_iou"]) - float(r0["same_id_refined_iou"])
            delta_final_iou_sum += float(r1["max_final_iou"]) - float(r0["max_final_iou"])
            net0 = int(r0["up_07"]) - int(r0["down_07"])
            net1 = int(r1["up_07"]) - int(r1["down_07"])
            delta_net_up_07 += (net1 - net0)
            delta_postproc_lost += (int(r1["postproc_lost_any"]) - int(r0["postproc_lost_any"]))

        paired_by_bucket[bname] = {
            "bucket": bname,
            "gt_count": n,
            "gained_final_hit_07": gained_final_hit,
            "lost_final_hit_07": lost_final_hit,
            "net_final_hit_07": gained_final_hit - lost_final_hit,
            "mean_delta_init_iou": (delta_init_iou_sum / n) if n > 0 else 0.0,
            "mean_delta_same_id_refined_iou": (delta_same_id_ref_iou_sum / n) if n > 0 else 0.0,
            "mean_delta_final_iou": (delta_final_iou_sum / n) if n > 0 else 0.0,
            "delta_same_id_net_up_07": delta_net_up_07,
            "delta_postproc_lost_any": delta_postproc_lost,
        }

    return {
        "paired_gt_count": len(sorted_keys),
        "buckets": paired_by_bucket,
    }


GT_CSV_FIELDS: Tuple[str, ...] = (
    "frame_id",
    "gt_idx",
    "distance_m",
    "bucket",
    "best_init_slot",
    "max_init_iou",
    "same_id_refined_iou",
    "max_refined_iou",
    "max_final_iou",
    "init_hit_05",
    "init_hit_07",
    "up_07",
    "down_07",
    "final_hit_07",
    "rescued_from_lt05",
    "postproc_lost_any",
    "miss_category",
)


def write_gt_records_csv(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=GT_CSV_FIELDS)
        writer.writeheader()
        for row in records:
            writer.writerow({k: row[k] for k in GT_CSV_FIELDS})


def read_gt_records_csv(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            rows.append({
                "frame_id": str(row["frame_id"]),
                "gt_idx": int(row["gt_idx"]),
                "distance_m": float(row["distance_m"]),
                "bucket": str(row["bucket"]),
                "best_init_slot": int(row["best_init_slot"]),
                "max_init_iou": float(row["max_init_iou"]),
                "same_id_refined_iou": float(row["same_id_refined_iou"]),
                "max_refined_iou": float(row["max_refined_iou"]),
                "max_final_iou": float(row["max_final_iou"]),
                "init_hit_05": int(row["init_hit_05"]),
                "init_hit_07": int(row["init_hit_07"]),
                "up_07": int(row["up_07"]),
                "down_07": int(row["down_07"]),
                "final_hit_07": int(row["final_hit_07"]),
                "rescued_from_lt05": int(row["rescued_from_lt05"]),
                "postproc_lost_any": int(row["postproc_lost_any"]),
                "miss_category": str(row["miss_category"]),
            })
    return rows


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
