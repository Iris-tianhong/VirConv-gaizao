"""Standalone 3769-frame KITTI validation & GT diagnostic exporter for T0 / A1 / A2p.

Evaluates any trained VirConv-T / A1 / A2p checkpoint under the fixed VirConv-T
protocol, verifies 3769 unique validation IDs, parses both R40 and R11 official
KITTI metrics, measures synchronized inference latency and peak GPU memory, and
exports per-frame predictions (result.pkl) + distance-stratified GT diagnostics.

Also supports optional shared-proposal replay (--replay-proposals-from) for
isolating RoI refinement behavior while keeping full-detector evaluation as the
official AP path.
"""

import argparse
import copy
import os
import pickle
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tools.experiments.virconv_graft.diagnostics import (
    aggregate_gt_records,
    build_frame_gt_records,
    parse_kitti_eval_text,
    valid_gt_mask_np,
    write_gt_records_csv,
    write_json,
)


def _boxes_iou3d_gpu_safe(boxes_a, boxes_b, iou_fn):
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return boxes_a.new_zeros((boxes_a.shape[0], boxes_b.shape[0]))
    return iou_fn(boxes_a[:, :7].contiguous(), boxes_b[:, :7].contiguous())


def attach_val_dataset_paths(cfg, data_root: Path, subset_dir: Optional[Path] = None) -> List[str]:
    """Bind DATA_PATH and test INFO_PATH; verify unique validation frame IDs."""
    data_root = Path(os.path.abspath(str(data_root)))
    cfg.DATA_CONFIG.DATA_PATH = data_root.as_posix()
    cfg.DATA_CONFIG.DATA_SPLIT["test"] = "val"

    info_root = Path(os.path.abspath(str(subset_dir))) if subset_dir is not None else data_root
    val_info_path = info_root / "kitti_infos_val.pkl"
    if not val_info_path.is_file():
        raise FileNotFoundError(f"Validation info pickle not found: {val_info_path}")
    with val_info_path.open("rb") as stream:
        infos = pickle.load(stream)
    val_ids = [str(row["point_cloud"]["lidar_idx"]).zfill(6) for row in infos]
    if len(set(val_ids)) != len(val_ids):
        raise ValueError("Duplicate frame IDs found in validation infos")
    val_txt = info_root / "ImageSets" / "val.txt"
    if val_txt.is_file():
        txt_ids = [line.strip().zfill(6) for line in val_txt.read_text().splitlines() if line.strip()]
        if txt_ids != val_ids:
            raise ValueError(f"ImageSets/val.txt disagrees with {val_info_path}")
    cfg.DATA_CONFIG.INFO_PATH["test"] = [val_info_path.as_posix()]
    return val_ids


def run_evaluation_and_diagnostics(
    cfg,
    model,
    dataloader,
    logger,
    result_dir: Path,
    epoch_id: Any = "eval",
    seed: int = 666,
    expected_frames: Optional[int] = 3769,
    max_samples: int = 0,
    save_stage_boxes: bool = False,
    save_kitti_txt: bool = False,
    replay_proposals: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Run deterministic single-GPU evaluation + distance-stratified GT diagnostics."""
    import torch
    import tqdm
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    from pcdet.models import load_data_to_gpu
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    from pcdet.utils import common_utils

    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    final_txt_dir = result_dir / "final_result" / "data"
    if save_kitti_txt:
        final_txt_dir.mkdir(parents=True, exist_ok=True)

    dataset = dataloader.dataset
    class_names = dataset.class_names

    was_training = model.training
    prev_diag_flag = getattr(model.roi_head, "graft_diag_export_enabled", False)
    rng_backup = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )

    try:
        common_utils.set_random_seed(seed)
        model.eval()
        model.roi_head.graft_diag_export_enabled = True

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        metric_counts: Dict[str, int] = {"gt_num": 0}
        for cur_thresh in cfg.MODEL.POST_PROCESSING.RECALL_THRESH_LIST:
            metric_counts[f"recall_roi_{cur_thresh}"] = 0
            metric_counts[f"recall_rcnn_{cur_thresh}"] = 0

        det_annos: List[Dict[str, Any]] = []
        gt_records: List[Dict[str, Any]] = []
        processed_frame_ids: List[str] = []
        processed_dataset_indices: List[int] = []
        info_pos = {
            str(info["point_cloud"]["lidar_idx"]).zfill(6): idx
            for idx, info in enumerate(dataset.kitti_infos)
        }
        stage_archive: Dict[str, Any] = {}
        graft_stat_accum: Dict[str, List[float]] = {}
        pool_feature_keys: Dict[str, Any] = {}

        total_frames_target = (
            len(dataset) if max_samples <= 0 else min(int(max_samples), len(dataset))
        )
        pbar = tqdm.tqdm(total=total_frames_target, leave=False, desc=f"eval_ep{epoch_id}", dynamic_ncols=True)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_start = time.perf_counter()

        seen_samples = 0
        for batch_dict in dataloader:
            if max_samples > 0 and seen_samples >= max_samples:
                break
            if max_samples > 0 and seen_samples + int(batch_dict["batch_size"]) > max_samples:
                # Trim last batch if needed during smoke runs
                pass

            load_data_to_gpu(batch_dict)
            if replay_proposals is not None:
                # Inject shared proposals transformed into view-0 frame so proposal_layer skips RPN NMS.
                bsz = int(batch_dict["batch_size"])
                first_f = str(batch_dict["frame_id"][0]).zfill(6)
                num_slots = replay_proposals[first_f]["initial_rois"].shape[0]
                inj_rois = batch_dict["gt_boxes"].new_zeros((bsz, num_slots, 7))
                inj_scores = batch_dict["gt_boxes"].new_zeros((bsz, num_slots))
                inj_labels = torch.ones((bsz, num_slots), dtype=torch.long, device=inj_rois.device)
                for b_i in range(bsz):
                    fid = str(batch_dict["frame_id"][b_i]).zfill(6)
                    if fid not in replay_proposals:
                        raise KeyError(f"Frame {fid} missing from replay_proposals archive")
                    rec_p = replay_proposals[fid]
                    r_lidar = torch.from_numpy(rec_p["initial_rois"]).to(inj_rois)
                    v_mask = torch.from_numpy(rec_p["initial_valid_mask"]).to(
                        device=inj_rois.device, dtype=torch.bool
                    )
                    if "transform_param" in batch_dict:
                        t0_param = batch_dict["transform_param"][b_i, 0]
                        transed = model.roi_head.x_trans_train.forward_with_param({
                            "boxes": r_lidar.clone(),
                            "transform_param": t0_param,
                        })["boxes"]
                        r_view0 = torch.where(v_mask.unsqueeze(-1), transed, torch.zeros_like(transed))
                    else:
                        r_view0 = r_lidar
                    inj_rois[b_i] = r_view0
                    inj_scores[b_i] = torch.from_numpy(rec_p["initial_proposal_scores"]).to(inj_scores)
                batch_dict["rois"] = inj_rois
                batch_dict["roi_scores"] = inj_scores
                batch_dict["roi_labels"] = inj_labels

            with torch.no_grad():
                pred_dicts, ret_dict, batch_dict = model(batch_dict)

            for cur_thresh in cfg.MODEL.POST_PROCESSING.RECALL_THRESH_LIST:
                metric_counts[f"recall_roi_{cur_thresh}"] += int(ret_dict.get(f"roi_{cur_thresh}", 0))
                metric_counts[f"recall_rcnn_{cur_thresh}"] += int(ret_dict.get(f"rcnn_{cur_thresh}", 0))
            metric_counts["gt_num"] += int(ret_dict.get("gt", 0))

            payload = batch_dict.pop("graft_diag_payload")
            if payload.get("pool_feature_keys"):
                pool_feature_keys = payload["pool_feature_keys"]
            for gk, gv in payload.get("graft_stats", {}).items():
                graft_stat_accum.setdefault(gk, []).append(float(gv))

            annos = dataset.generate_prediction_dicts(
                batch_dict,
                pred_dicts,
                class_names,
                output_path=final_txt_dir if save_kitti_txt else None,
            )

            bsz = int(batch_dict["batch_size"])
            for b_i in range(bsz):
                if max_samples > 0 and seen_samples >= max_samples:
                    break
                raw_fid = batch_dict["frame_id"][b_i]
                if isinstance(raw_fid, bytes):
                    raw_fid = raw_fid.decode("utf-8")
                fid = str(raw_fid).zfill(6)

                anno = annos[b_i]
                det_annos.append(anno)
                processed_frame_ids.append(fid)
                processed_dataset_indices.append(info_pos[fid])

                # Compute GT-level 3D IoUs in original LiDAR frame:
                gt_all = batch_dict["gt_boxes"][b_i]
                gt_np = gt_all.detach().cpu().numpy()
                gt_mask = valid_gt_mask_np(gt_np)
                gt_valid_t = gt_all[torch.from_numpy(gt_mask).to(device=gt_all.device), :7]
                gt_valid_np = gt_np[gt_mask, :7]

                valid_prop_mask = payload["initial_valid_mask"][b_i]
                valid_slots = torch.nonzero(valid_prop_mask, as_tuple=False).squeeze(-1)
                init_boxes_b = payload["initial_rois"][b_i][valid_prop_mask, :7]
                mean_boxes_b = payload["mean_boxes"][b_i][valid_prop_mask, :7]
                final_boxes_np = np.asarray(anno["boxes_lidar"], dtype=np.float32).reshape(-1, 7)
                final_boxes_b = torch.from_numpy(final_boxes_np).to(
                    device=gt_all.device, dtype=init_boxes_b.dtype
                )

                if gt_valid_t.shape[0] > 0:
                    iou_init = _boxes_iou3d_gpu_safe(
                        init_boxes_b, gt_valid_t, iou3d_nms_utils.boxes_iou3d_gpu
                    ).detach().cpu().numpy()
                    iou_ref = _boxes_iou3d_gpu_safe(
                        mean_boxes_b, gt_valid_t, iou3d_nms_utils.boxes_iou3d_gpu
                    ).detach().cpu().numpy()
                    iou_fin = _boxes_iou3d_gpu_safe(
                        final_boxes_b, gt_valid_t, iou3d_nms_utils.boxes_iou3d_gpu
                    ).detach().cpu().numpy()
                    frame_rows = build_frame_gt_records(
                        frame_id=fid,
                        gt_boxes_valid=gt_valid_np,
                        iou_init_matrix=iou_init,
                        iou_refined_matrix=iou_ref,
                        iou_final_matrix=iou_fin,
                        valid_proposal_slot_ids=valid_slots.detach().cpu().tolist(),
                    )
                    gt_records.extend(frame_rows)

                if save_stage_boxes:
                    stage_archive[fid] = {
                        "initial_rois": payload["initial_rois"][b_i, :, :7].detach().cpu().numpy().astype(np.float32),
                        "initial_valid_mask": valid_prop_mask.detach().cpu().numpy().astype(bool),
                        "proposal_ids": payload["proposal_ids"][b_i].detach().cpu().numpy().astype(np.int32),
                        "initial_proposal_scores": payload["initial_proposal_scores"][b_i].detach().cpu().numpy().astype(np.float32),
                        "stage_boxes": np.stack(
                            [sb[b_i, :, :7].detach().cpu().numpy().astype(np.float32) for sb in payload["stage_boxes"]],
                            axis=0,
                        ),
                        "stage_scores": np.stack(
                            [ss[b_i].detach().cpu().numpy().astype(np.float32) for ss in payload["stage_scores"]],
                            axis=0,
                        ),
                        "mean_boxes": payload["mean_boxes"][b_i, :, :7].detach().cpu().numpy().astype(np.float32),
                        "mean_scores": payload["mean_scores"][b_i].detach().cpu().numpy().astype(np.float32),
                        "fusion_flow_boxes_p": payload["fusion_flow_boxes_p"][b_i, :, :7].detach().cpu().numpy().astype(np.float32),
                        "postprocessed_boxes_lidar": final_boxes_np,
                        "postprocessed_scores": np.asarray(anno["score"], dtype=np.float32),
                    }

                seen_samples += 1
                pbar.update(1)

        pbar.close()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        eval_seconds = time.perf_counter() - wall_start
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            if torch.cuda.is_available()
            else 0.0
        )

        exp_cnt = expected_frames if max_samples <= 0 else seen_samples
        diag_summary = aggregate_gt_records(
            gt_records,
            processed_frame_ids=processed_frame_ids,
            expected_frame_count=exp_cnt,
        )

        eval_gt_annos = [
            copy.deepcopy(dataset.kitti_infos[idx]["annos"]) for idx in processed_dataset_indices
        ]
        result_str, kitti_dict = kitti_eval.get_official_eval_result(
            eval_gt_annos, copy.deepcopy(det_annos), class_names
        )
        parsed_both = parse_kitti_eval_text(result_str)

        metrics_out: Dict[str, float] = {}
        gt_num_cnt = max(metric_counts["gt_num"], 1)
        for cur_thresh in cfg.MODEL.POST_PROCESSING.RECALL_THRESH_LIST:
            metrics_out[f"recall/roi_{cur_thresh}"] = metric_counts[f"recall_roi_{cur_thresh}"] / gt_num_cnt
            metrics_out[f"recall/rcnn_{cur_thresh}"] = metric_counts[f"recall_rcnn_{cur_thresh}"] / gt_num_cnt

        for k, v in kitti_dict.items():
            metrics_out[k] = float(v)
        for k, v in parsed_both.items():
            metrics_out.setdefault(k, float(v))

        n_frames = max(len(processed_frame_ids), 1)
        metrics_out["eval_seconds"] = float(eval_seconds)
        metrics_out["ms_per_frame"] = float(eval_seconds * 1000.0 / n_frames)
        metrics_out["peak_gpu_mem_mb"] = peak_vram_mb
        metrics_out["unique_val_frames"] = float(len(processed_frame_ids))

        with (result_dir / "result.pkl").open("wb") as stream:
            pickle.dump(det_annos, stream)
        (result_dir / "kitti_eval.txt").write_text(result_str, encoding="utf-8")
        write_gt_records_csv(result_dir / "gt_diagnostics.csv", gt_records)

        graft_means = {
            k: (sum(vals) / len(vals)) for k, vals in sorted(graft_stat_accum.items()) if vals
        }
        full_diag_payload = {
            "epoch": epoch_id,
            "seed": seed,
            "replay_proposals_mode": replay_proposals is not None,
            "unique_frame_count": len(processed_frame_ids),
            "first_5_frame_ids": processed_frame_ids[:5],
            "last_5_frame_ids": processed_frame_ids[-5:],
            "eval_seconds": eval_seconds,
            "ms_per_frame": metrics_out["ms_per_frame"],
            "peak_gpu_mem_mb": peak_vram_mb,
            "pool_feature_keys": pool_feature_keys,
            "graft_inference_stats": graft_means,
            "metrics": metrics_out,
            "distance_diagnostics": diag_summary,
        }
        write_json(result_dir / "eval_metrics.json", metrics_out)
        write_json(result_dir / "diagnostic_summary.json", full_diag_payload)

        if save_stage_boxes:
            with (result_dir / "proposals_and_stages.pkl").open("wb") as stream:
                pickle.dump(
                    {"seed": seed, "epoch": epoch_id, "frames": stage_archive},
                    stream,
                )

        if logger is not None:
            logger.info(
                "Epoch %s eval (%d unique frames): Car_3d/moderate_R40=%.4f, R11=%.4f, "
                "ms/frame=%.2f, peak_VRAM=%.1f MB",
                str(epoch_id),
                len(processed_frame_ids),
                metrics_out.get("Car_3d/moderate_R40", float("nan")),
                metrics_out.get("Car_3d/moderate_R11", float("nan")),
                metrics_out["ms_per_frame"],
                peak_vram_mb,
            )
            logger.info("\n%s", result_str)

        return full_diag_payload
    finally:
        model.roi_head.graft_diag_export_enabled = prev_diag_flag
        model.train(was_training)
        random.setstate(rng_backup[0])
        np.random.set_state(rng_backup[1])
        torch.set_rng_state(rng_backup[2])
        if rng_backup[3] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng_backup[3])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg-file", required=True, help="YAML config path (T0 / A1 / A2p)")
    parser.add_argument("--ckpt", type=Path, required=True, help="Checkpoint (.pth) to evaluate")
    parser.add_argument("--data-root", type=Path, required=True, help="Original complete KITTI root")
    parser.add_argument("--subset-dir", type=Path, default=None, help="Optional KITTI-mini directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh evaluation output directory")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full 3769 validation frames")
    parser.add_argument("--save-stage-boxes", action="store_true", help="Save proposals_and_stages.pkl")
    parser.add_argument("--save-kitti-txt", action="store_true", help="Write per-frame KITTI .txt labels")
    parser.add_argument(
        "--replay-proposals-from",
        type=Path,
        default=None,
        help="Optional proposals_and_stages.pkl from another run to isolate refinement on shared proposals",
    )
    args = parser.parse_args()

    if not args.ckpt.is_file():
        parser.error(f"Checkpoint does not exist: {args.ckpt}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"Output directory already exists and is non-empty: {args.output_dir}")

    import torch
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network
    from pcdet.utils import common_utils

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = common_utils.create_logger(str(args.output_dir / "eval.log"), rank=0)

    cfg_from_yaml_file(args.cfg_file, cfg)
    val_ids = attach_val_dataset_paths(cfg, args.data_root, args.subset_dir)
    if args.max_samples <= 0 and len(val_ids) != 3769:
        raise ValueError(f"Full validation requires 3769 frames, found {len(val_ids)}")

    common_utils.set_random_seed(args.seed)
    val_set, val_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=False,
        workers=args.workers,
        logger=logger,
        training=False,
    )

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=val_set)
    model.load_params_from_file(filename=str(args.ckpt), logger=logger, to_cpu=False)
    model.cuda()

    replay_data = None
    if args.replay_proposals_from is not None:
        with Path(args.replay_proposals_from).open("rb") as stream:
            loaded_prop = pickle.load(stream)
        replay_data = loaded_prop["frames"]

    run_evaluation_and_diagnostics(
        cfg=cfg,
        model=model,
        dataloader=val_loader,
        logger=logger,
        result_dir=args.output_dir,
        epoch_id="standalone_eval",
        seed=args.seed,
        expected_frames=3769 if args.max_samples <= 0 else args.max_samples,
        max_samples=args.max_samples,
        save_stage_boxes=args.save_stage_boxes,
        save_kitti_txt=args.save_kitti_txt,
        replay_proposals=replay_data,
    )


if __name__ == "__main__":
    main()
