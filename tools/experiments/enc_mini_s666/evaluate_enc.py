"""Deterministic 3,769-frame KITTI evaluator & RPN/Refined Recall@0.7 diagnostics for `enc_mini_s666`.

Implements §6 & §7 of `docs/VirConvT_主干替换提示词_Seed666.md`:
1. Extracts official KITTI Car **3D AP_R40 IoU 0.70** (Easy, Moderate, Hard) in full unrounded
   float precision (for ranking) alongside formatted 4-decimal display values, explicitly
   separating 3D AP_R40@0.70 from BEV, R11, and 0.50 thresholds.
2. Captures initial RPN `rois` immediately after `TEDMHead.proposal_layer` and before
   `multi_grid_pool_aggregation` (`graft_diag_export_enabled=True`), converts both initial
   proposals and refined predictions into the unified original LiDAR coordinate frame, and
   computes **RPN Recall@0.7** and **Refined Recall@0.7** (plus Post-NMS Final Recall@0.7)
   overall and across `[0, 20)m`, `[20, 40)m`, `[40, +inf)m` distance buckets with matched
   3D center error (meters).
3. Measures synchronized CUDA peak memory and inference latency (plus optional dedicated
   `batch=1` warmup + synchronized latency benchmark).
4. Supports double-evaluation determinism verification (`--verify-twice`) to confirm zero
   randomness jitter when `DETERMINISTIC_EVAL_DISCARD: True`.
"""

import argparse
import copy
import json
import math
import os
import pickle
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tools.experiments.enc_mini_s666.data_audit import (
    bind_and_verify_kitti_mini,
    resolve_subset_and_data_roots,
)
from tools.experiments.virconv_graft.diagnostics import (
    DISTANCE_BUCKETS,
    distance_bucket_of,
    parse_kitti_eval_text,
    valid_gt_mask_np,
)


def _safe_iou3d(boxes_a, boxes_b, iou_fn):
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return boxes_a.new_zeros((boxes_a.shape[0], boxes_b.shape[0]))
    return iou_fn(boxes_a[:, :7].contiguous(), boxes_b[:, :7].contiguous())


def _summarize_recall_and_center_error(gt_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for bucket in DISTANCE_BUCKETS:
        rows = gt_rows if bucket == "All" else [r for r in gt_rows if r["bucket"] == bucket]
        n_gt = len(rows)
        rpn_hits = [r for r in rows if r["rpn_hit_07"]]
        ref_hits = [r for r in rows if r["refined_hit_07"]]
        fin_hits = [r for r in rows if r["final_hit_07"]]

        rpn_errs = [r["rpn_center_err_m"] for r in rpn_hits if r["rpn_center_err_m"] is not None]
        ref_errs = [r["refined_center_err_m"] for r in ref_hits if r["refined_center_err_m"] is not None]
        fin_errs = [r["final_center_err_m"] for r in fin_hits if r["final_center_err_m"] is not None]

        out[bucket] = {
            "gt_count": n_gt,
            "rpn_recall_07": (len(rpn_hits) / n_gt) if n_gt > 0 else 0.0,
            "refined_recall_07": (len(ref_hits) / n_gt) if n_gt > 0 else 0.0,
            "final_post_nms_recall_07": (len(fin_hits) / n_gt) if n_gt > 0 else 0.0,
            "rpn_hit_07_count": len(rpn_hits),
            "refined_hit_07_count": len(ref_hits),
            "final_hit_07_count": len(fin_hits),
            "rpn_matched_center_err_mean_m": float(np.mean(rpn_errs)) if rpn_errs else None,
            "refined_matched_center_err_mean_m": float(np.mean(ref_errs)) if ref_errs else None,
            "final_matched_center_err_mean_m": float(np.mean(fin_errs)) if fin_errs else None,
            "refined_matched_center_err_p90_m": float(np.percentile(ref_errs, 90)) if ref_errs else None,
        }
    return out


def measure_batch1_latency_ms(
    model,
    dataset,
    warmup: int = 5,
    timed_iters: int = 20,
) -> Dict[str, Any]:
    """Measure pure model forward latency (excluding disk I/O) at batch=1, same ROT_NUM, CUDA-synced."""
    import torch
    from pcdet.models import load_data_to_gpu

    if len(dataset) == 0:
        return {"measured": False}

    was_training = model.training
    prev_diag = getattr(model.roi_head, "graft_diag_export_enabled", False)
    try:
        model.eval()
        model.roi_head.graft_diag_export_enabled = False
        raw_sample = dataset[0]
        collate_base = dataset.collate_batch([raw_sample])

        with torch.no_grad():
            for _ in range(max(warmup, 1)):
                b = copy.deepcopy(collate_base)
                load_data_to_gpu(b)
                model(b)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            times_ms: List[float] = []
            n_runs = min(max(timed_iters, 1), max(len(dataset), 1))
            # Pre-load samples on CPU so disk read is excluded (explicitly noted per §6)
            preloaded = []
            for idx in range(min(n_runs, 8)):
                preloaded.append(dataset.collate_batch([dataset[idx]]))

            for i in range(n_runs):
                b = copy.deepcopy(preloaded[i % len(preloaded)])
                load_data_to_gpu(b)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(b)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)

            peak_mb = (
                float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
                if torch.cuda.is_available()
                else 0.0
            )
            return {
                "measured": True,
                "batch_size": 1,
                "rot_num": int(dataset.rot_num),
                "includes_disk_dataloader_io": False,
                "warmup_iters": warmup,
                "timed_iters": n_runs,
                "mean_ms": float(np.mean(times_ms)),
                "median_ms": float(np.median(times_ms)),
                "p90_ms": float(np.percentile(times_ms, 90)),
                "peak_allocated_mb_batch1": peak_mb,
            }
    finally:
        model.roi_head.graft_diag_export_enabled = prev_diag
        model.train(was_training)


def run_enc_evaluation(
    cfg,
    model,
    val_loader,
    result_dir: Path,
    epoch_label: Any = "eval",
    seed: int = 666,
    expected_frames: Optional[int] = 3769,
    max_samples: int = 0,
    save_predictions: bool = True,
    measure_latency: bool = False,
    logger=None,
) -> Dict[str, Any]:
    """Run deterministic validation without advancing caller's training RNG stream."""
    import torch
    import tqdm
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    from pcdet.models import load_data_to_gpu
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    from pcdet.utils import common_utils

    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    dataset = val_loader.dataset
    class_names = dataset.class_names

    was_training = model.training
    prev_diag_flag = getattr(model.roi_head, "graft_diag_export_enabled", False)
    rng_state = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )

    try:
        common_utils.set_random_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        model.eval()
        model.roi_head.graft_diag_export_enabled = True

        det_annos: List[Dict[str, Any]] = []
        gt_rows: List[Dict[str, Any]] = []
        seen_fids: List[str] = []
        seen_info_indices: List[int] = []
        info_pos = {
            str(info["point_cloud"]["lidar_idx"]).zfill(6): idx
            for idx, info in enumerate(dataset.kitti_infos)
        }

        target_n = len(dataset) if max_samples <= 0 else min(int(max_samples), len(dataset))
        pbar = tqdm.tqdm(total=target_n, leave=False, desc=f"val_{epoch_label}", dynamic_ncols=True)

        t_start = time.perf_counter()
        seen = 0
        for batch_dict in val_loader:
            if max_samples > 0 and seen >= max_samples:
                break
            load_data_to_gpu(batch_dict)
            with torch.no_grad():
                pred_dicts, _, batch_dict = model(batch_dict)

            payload = batch_dict.pop("graft_diag_payload")
            annos = dataset.generate_prediction_dicts(batch_dict, pred_dicts, class_names, output_path=None)

            bsz = int(batch_dict["batch_size"])
            for b_i in range(bsz):
                if max_samples > 0 and seen >= max_samples:
                    break
                raw_fid = batch_dict["frame_id"][b_i]
                if isinstance(raw_fid, bytes):
                    raw_fid = raw_fid.decode("utf-8")
                fid = str(raw_fid).zfill(6)

                anno = annos[b_i]
                det_annos.append(anno)
                seen_fids.append(fid)
                seen_info_indices.append(info_pos[fid])

                # Coordinate system note (§6 bullet 6):
                # - `gt_all` (`batch_dict['gt_boxes']` when `gt_boxes` in val is untransformed original LiDAR;
                #   note in X_TRANS.input_transform: `gt_boxes` without suffix is view-0 transformed! Wait:
                #   let's check original untransformed GT from `dataset.kitti_infos[info_pos[fid]]['annos']['gt_boxes_lidar']`!)
                # Using `kitti_infos[info_pos[fid]]['annos']['gt_boxes_lidar']` Filtered to `class_names`
                # guarantees 100% untransformed original LiDAR coordinate system!
                info_annos = dataset.kitti_infos[info_pos[fid]].get("annos", {})
                if "name" in info_annos and len(info_annos["name"]) > 0:
                    non_dc_names = np.asarray([n for n in info_annos["name"] if n != "DontCare"])
                    if "gt_boxes_lidar" in info_annos and len(info_annos["gt_boxes_lidar"]) == len(non_dc_names):
                        cls_mask = np.isin(non_dc_names, class_names)
                        gt_valid_np = np.asarray(info_annos["gt_boxes_lidar"], dtype=np.float32).reshape(-1, 7)[cls_mask]
                    else:
                        from pcdet.utils import box_utils, common_utils as _cu

                        clean_a = _cu.drop_info_with_name(copy.deepcopy(info_annos), name="DontCare")
                        if len(clean_a["name"]) > 0:
                            gt_cam = np.concatenate(
                                [clean_a["location"], clean_a["dimensions"], clean_a["rotation_y"][..., np.newaxis]],
                                axis=1,
                            ).astype(np.float32)
                            calib_f = dataset.get_calib(fid)
                            gt_lid = box_utils.boxes3d_kitti_camera_to_lidar(gt_cam, calib_f)
                            cls_mask = np.isin(np.asarray(clean_a["name"]), class_names)
                            gt_valid_np = np.asarray(gt_lid[cls_mask], dtype=np.float32).reshape(-1, 7)
                        else:
                            gt_valid_np = np.zeros((0, 7), dtype=np.float32)
                else:
                    gt_np = batch_dict["gt_boxes"][b_i].detach().cpu().numpy()
                    gt_valid_np = gt_np[valid_gt_mask_np(gt_np), :7].astype(np.float32)

                gt_valid_t = torch.from_numpy(gt_valid_np).to(
                    device=payload["initial_rois"].device, dtype=payload["initial_rois"].dtype
                )

                # Both `payload['initial_rois']` (via `pred_x_trans(..., 0, transform_param)`) and
                # `payload['mean_boxes']` (mean of `pred_x_trans(..., i, transform_param)` across views)
                # and `anno['boxes_lidar']` are in the unified original LiDAR coordinate frame!
                valid_prop_mask = payload["initial_valid_mask"][b_i]
                init_boxes_b = payload["initial_rois"][b_i][valid_prop_mask, :7]
                ref_boxes_b = payload["mean_boxes"][b_i][valid_prop_mask, :7]
                fin_boxes_np = np.asarray(anno["boxes_lidar"], dtype=np.float32).reshape(-1, 7)
                fin_boxes_b = torch.from_numpy(fin_boxes_np).to(
                    device=gt_valid_t.device, dtype=gt_valid_t.dtype
                )

                if gt_valid_t.shape[0] > 0:
                    iou_rpn = _safe_iou3d(init_boxes_b, gt_valid_t, iou3d_nms_utils.boxes_iou3d_gpu).detach().cpu().numpy()
                    iou_ref = _safe_iou3d(ref_boxes_b, gt_valid_t, iou3d_nms_utils.boxes_iou3d_gpu).detach().cpu().numpy()
                    iou_fin = _safe_iou3d(fin_boxes_b, gt_valid_t, iou3d_nms_utils.boxes_iou3d_gpu).detach().cpu().numpy()

                    init_np = init_boxes_b.detach().cpu().numpy()
                    ref_np = ref_boxes_b.detach().cpu().numpy()

                    for g_idx in range(gt_valid_np.shape[0]):
                        gt_xyz = gt_valid_np[g_idx, :3]
                        dist_xy = float(np.linalg.norm(gt_xyz[:2]))
                        bkt = distance_bucket_of(dist_xy)

                        if iou_rpn.shape[0] > 0:
                            rpn_best_i = int(np.argmax(iou_rpn[:, g_idx]))
                            rpn_max = float(iou_rpn[rpn_best_i, g_idx])
                            rpn_err = float(np.linalg.norm(init_np[rpn_best_i, :3] - gt_xyz)) if rpn_max >= 0.7 else None
                        else:
                            rpn_max, rpn_err = 0.0, None

                        if iou_ref.shape[0] > 0:
                            ref_best_i = int(np.argmax(iou_ref[:, g_idx]))
                            ref_max = float(iou_ref[ref_best_i, g_idx])
                            ref_err = float(np.linalg.norm(ref_np[ref_best_i, :3] - gt_xyz)) if ref_max >= 0.7 else None
                        else:
                            ref_max, ref_err = 0.0, None

                        if iou_fin.shape[0] > 0:
                            fin_best_i = int(np.argmax(iou_fin[:, g_idx]))
                            fin_max = float(iou_fin[fin_best_i, g_idx])
                            fin_err = float(np.linalg.norm(fin_boxes_np[fin_best_i, :3] - gt_xyz)) if fin_max >= 0.7 else None
                        else:
                            fin_max, fin_err = 0.0, None

                        gt_rows.append(
                            {
                                "frame_id": fid,
                                "gt_idx": g_idx,
                                "distance_xy_m": dist_xy,
                                "bucket": bkt,
                                "rpn_max_iou3d": rpn_max,
                                "refined_max_iou3d": ref_max,
                                "final_max_iou3d": fin_max,
                                "rpn_hit_07": rpn_max >= 0.7,
                                "refined_hit_07": ref_max >= 0.7,
                                "final_hit_07": fin_max >= 0.7,
                                "rpn_center_err_m": rpn_err,
                                "refined_center_err_m": ref_err,
                                "final_center_err_m": fin_err,
                            }
                        )

                seen += 1
                pbar.update(1)

        pbar.close()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        eval_wall_sec = time.perf_counter() - t_start
        eval_peak_mb = (
            float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
            if torch.cuda.is_available()
            else 0.0
        )

        if expected_frames is not None and max_samples <= 0:
            if len(seen_fids) != expected_frames or len(set(seen_fids)) != expected_frames:
                raise RuntimeError(
                    f"Expected {expected_frames} unique val frames, got {len(seen_fids)} ({len(set(seen_fids))} unique)"
                )

        eval_gt_annos = [copy.deepcopy(dataset.kitti_infos[idx]["annos"]) for idx in seen_info_indices]
        eval_det_annos = copy.deepcopy(det_annos)
        result_str, result_dict = kitti_eval.get_official_eval_result(
            eval_gt_annos, eval_det_annos, current_classes=class_names
        )

        parsed_text_metrics = parse_kitti_eval_text(result_str)
        merged_metrics: Dict[str, float] = {}
        for k, v in result_dict.items():
            merged_metrics[str(k)] = float(v)
        for k, v in parsed_text_metrics.items():
            merged_metrics.setdefault(str(k), float(v))

        car_3d_r40 = {
            "easy": float(merged_metrics["Car_3d/easy_R40"]),
            "moderate": float(merged_metrics["Car_3d/moderate_R40"]),
            "hard": float(merged_metrics["Car_3d/hard_R40"]),
        }
        if not all(math.isfinite(v) for v in car_3d_r40.values()):
            raise ValueError(f"Non-finite KITTI Car 3D AP_R40@0.70: {car_3d_r40}")

        recall_diag = _summarize_recall_and_center_error(gt_rows)

        latency_info = {"measured": False}
        if measure_latency:
            latency_info = measure_batch1_latency_ms(model, dataset)

        (result_dir / "kitti_official_eval.txt").write_text(result_str, encoding="utf-8")
        if save_predictions:
            with (result_dir / "result.pkl").open("wb") as stream:
                pickle.dump(det_annos, stream)

        summary = {
            "epoch": epoch_label,
            "seed": seed,
            "evaluated_frames": len(seen_fids),
            "coordinate_frame_for_recall": "original_untransformed_lidar_xyz_lwh_heading",
            "proposal_count_per_frame_cap": int(cfg.MODEL.ROI_HEAD.NMS_CONFIG.TEST.NMS_POST_MAXSIZE),
            "car_3d_ap_r40_iou070": car_3d_r40,
            "rpn_recall_07": recall_diag["All"]["rpn_recall_07"],
            "refined_recall_07": recall_diag["All"]["refined_recall_07"],
            "final_post_nms_recall_07": recall_diag["All"]["final_post_nms_recall_07"],
            "distance_buckets_recall_07": recall_diag,
            "eval_wall_seconds": eval_wall_sec,
            "eval_peak_allocated_mb": eval_peak_mb,
            "batch1_latency": latency_info,
            "all_kitti_metrics": merged_metrics,
        }
        (result_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if logger is not None:
            logger.info("**************** Evaluation (%s) ****************", epoch_label)
            logger.info("\n%s", result_str)
            logger.info(
                "Car 3D AP_R40@0.70 | Easy=%.4f | Mod.=%.6f | Hard=%.4f | RPN_R@0.7=%.4f | Ref_R@0.7=%.4f | PeakVRAM=%.1f MB",
                car_3d_r40["easy"],
                car_3d_r40["moderate"],
                car_3d_r40["hard"],
                summary["rpn_recall_07"],
                summary["refined_recall_07"],
                eval_peak_mb,
            )

        return summary
    finally:
        random.setstate(rng_state[0])
        np.random.set_state(rng_state[1])
        torch.set_rng_state(rng_state[2])
        if rng_state[3] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng_state[3])
        model.roi_head.graft_diag_export_enabled = prev_diag_flag
        model.train(was_training)


def main():
    parser = argparse.ArgumentParser(description="Standalone deterministic 3769-frame KITTI evaluator for enc_mini_s666")
    parser.add_argument("--cfg-file", type=str, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--subset-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full 3769 validation frames")
    parser.add_argument("--measure-latency", action="store_true", default=True)
    parser.add_argument("--no-measure-latency", dest="measure_latency", action="store_false")
    parser.add_argument("--verify-twice", action="store_true", help="Run twice to verify zero randomness jitter")
    parser.add_argument("--allow-local-fallback", action="store_true")
    args = parser.parse_args()

    if args.allow_local_fallback:
        from tools.experiments.enc_mini_s666._local_sparse_fallback import install_exact_local_fallback

        install_exact_local_fallback()

    import torch
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network
    from pcdet.utils import common_utils

    cfg_local = copy.deepcopy(cfg)
    cfg_from_yaml_file(args.cfg_file, cfg_local)
    data_root, subset_dir = resolve_subset_and_data_roots(args.data_root, args.subset_dir)
    out_dir = Path(os.path.abspath(str(args.output_dir)))
    out_dir.mkdir(parents=True, exist_ok=True)

    bind_and_verify_kitti_mini(cfg_local, data_root, subset_dir, isolated_index_dir=out_dir / "isolated_indices")
    logger = common_utils.create_logger(str(out_dir / "eval.log"))

    val_set, val_loader, _ = build_dataloader(
        dataset_cfg=cfg_local.DATA_CONFIG,
        class_names=cfg_local.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=False,
        workers=args.workers,
        logger=logger,
        training=False,
    )
    model = build_network(model_cfg=copy.deepcopy(cfg_local.MODEL), num_class=len(cfg_local.CLASS_NAMES), dataset=val_set)
    model.load_params_from_file(filename=str(args.ckpt), logger=logger, to_cpu=False)
    model.cuda()
    model.eval()

    expected = 3769 if args.max_samples <= 0 else None
    res1 = run_enc_evaluation(
        cfg_local,
        model,
        val_loader,
        result_dir=out_dir,
        epoch_label="standalone_pass1",
        seed=args.seed,
        expected_frames=expected,
        max_samples=args.max_samples,
        save_predictions=True,
        measure_latency=args.measure_latency,
        logger=logger,
    )

    if args.verify_twice:
        res2 = run_enc_evaluation(
            cfg_local,
            model,
            val_loader,
            result_dir=out_dir / "verify_pass2",
            epoch_label="standalone_pass2",
            seed=args.seed,
            expected_frames=expected,
            max_samples=args.max_samples,
            save_predictions=False,
            measure_latency=False,
            logger=logger,
        )
        diff_mod = abs(res1["car_3d_ap_r40_iou070"]["moderate"] - res2["car_3d_ap_r40_iou070"]["moderate"])
        jitter = {
            "pass1_moderate_r40": res1["car_3d_ap_r40_iou070"]["moderate"],
            "pass2_moderate_r40": res2["car_3d_ap_r40_iou070"]["moderate"],
            "abs_diff_moderate_r40": diff_mod,
            "abs_diff_rpn_recall_07": abs(res1["rpn_recall_07"] - res2["rpn_recall_07"]),
            "abs_diff_refined_recall_07": abs(res1["refined_recall_07"] - res2["refined_recall_07"]),
        }
        (out_dir / "double_eval_jitter.json").write_text(json.dumps(jitter, indent=2), encoding="utf-8")
        logger.info("Double-eval jitter check: %s", jitter)


if __name__ == "__main__":
    main()
