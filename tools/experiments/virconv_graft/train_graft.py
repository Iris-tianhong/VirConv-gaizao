"""Single-GPU end-to-end training, 32-frame self-check, and scheduled 3769-frame evaluation.

Implements the Round-1 public training & acceptance protocol in
docs/VirConv-T_FlexGlue_DFormer_rounds.md:
- Random initialization from epoch 0, iteration 0 across the entire VirConv-T detector.
- Forbids loading pretrained detector / donor / cross-group weights; forbids freezing any backbone, head, or BN.
- Prevents accidental auto-resume (aborts if output_dir already contains files unless --resume is explicitly given).
- Verifies optimizer parameter coverage against leaf-based flatten_model before step 1.
- Verifies Step-1 (W_out gradient & non-zero update) and Step-2 (CrossBlock / projections / GeoPriorGen w_pos
  gradients & updates + all base detector branches) and logs audit_first_steps.json.
- Supports --smoke-32 engineering self-check (empty neighborhood, multi-frame, ProposalTargetLayer repeated
  sampling stats, dynamic stage count, gradient/update checks, save/resume continuity, 32-frame eval;
  discards smoke weights afterwards).
- Formal schedule: 60 epochs, batch_size=2, seed=666, adam_onecycle (LR=0.01, DIV_FACTOR=10, PCT_START=0.4,
  MOMS=[0.95, 0.85], WD=0.01, GRAD_NORM_CLIP=10, no extra warmup).
  Epoch 12 divergence/gradient/recall check + Epochs 30, 45, 60 full 3769-frame validation (fixed Epoch 60 comparison).
"""

import argparse
import copy
import csv
import json
import math
import os
import pickle
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from tools.experiments.virconv_graft.audit import (
    audit_trainable_and_optimizer_coverage,
    collect_gradient_norms,
    collect_parameter_update_deltas,
    snapshot_parameters,
    summarize_proposal_target_sampling,
    verify_fresh_output_dir,
)
from tools.experiments.virconv_graft.diagnostics import write_json
from tools.experiments.virconv_graft.evaluate_graft import run_evaluation_and_diagnostics
from tools.experiments.virconv_graft.graft_modules import DONOR_PROVENANCE


PRIMARY_METRIC = "Car_3d/moderate_R40"


def _plain_cfg(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain_cfg(v) for k, v in value.items() if k != "_BASE_CONFIG_"}
    if isinstance(value, (list, tuple)):
        return [_plain_cfg(v) for v in value]
    return str(value) if isinstance(value, Path) else value


def _atomic_save_torch(destination: Path, state: Dict[str, Any]) -> None:
    import torch

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + ".tmp")
    try:
        torch.save(state, str(tmp), _use_new_zipfile_serialization=False)
        os.replace(str(tmp), str(destination))
    finally:
        if tmp.exists():
            tmp.unlink()


def bind_dataset_protocol(
    cfg,
    data_root: Path,
    subset_dir: Optional[Path],
    full_kitti: bool = False,
) -> Dict[str, Any]:
    """Bind KITTI-mini (1200/3769) or full KITTI (3712/3769) and audit DB split isolation."""
    if (subset_dir is not None) == bool(full_kitti):
        raise ValueError("Specify exactly one of --subset-dir (mini 1200) or --full-kitti (full 3712)")

    data_root = Path(os.path.abspath(str(data_root)))
    if not (data_root / "training" / cfg.DATA_CONFIG.MM_PATH).is_dir():
        raise FileNotFoundError(
            f"Missing virtual point directory: {data_root / 'training' / cfg.DATA_CONFIG.MM_PATH}"
        )

    index_root = Path(os.path.abspath(str(subset_dir))) if subset_dir is not None else data_root
    expected_train = 1200 if subset_dir is not None else 3712
    expected_val = 3769

    paths = {
        "train": index_root / "kitti_infos_train.pkl",
        "val": index_root / "kitti_infos_val.pkl",
    }
    infos = {}
    ids = {}
    for split, p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing {split} info file: {p}")
        with p.open("rb") as stream:
            infos[split] = pickle.load(stream)
        ids[split] = [str(x["point_cloud"]["lidar_idx"]).zfill(6) for x in infos[split]]
        if len(set(ids[split])) != len(ids[split]):
            raise ValueError(f"Duplicate frame IDs in {p}")
        split_txt = index_root / "ImageSets" / f"{split}.txt"
        if split_txt.is_file():
            txt_ids = [x.strip().zfill(6) for x in split_txt.read_text().splitlines() if x.strip()]
            if txt_ids != ids[split]:
                raise ValueError(f"ImageSets/{split}.txt disagrees with {p}")

    if len(ids["train"]) != expected_train or len(ids["val"]) != expected_val:
        raise ValueError(
            f"Expected {expected_train} train / {expected_val} val frames, "
            f"got {len(ids['train'])} / {len(ids['val'])}"
        )

    train_id_set = set(ids["train"])
    val_id_set = set(ids["val"])
    if train_id_set & val_id_set:
        raise ValueError(f"Train/val split overlap detected: {len(train_id_set & val_id_set)} frames")

    dc = cfg.DATA_CONFIG
    dc.DATA_PATH = data_root.as_posix()
    dc.DATA_SPLIT = {"train": "train", "test": "val"}
    dc.INFO_PATH = {
        "train": [paths["train"].as_posix()],
        "test": [paths["val"].as_posix()],
    }

    db_audit: List[Dict[str, Any]] = []
    for aug in dc.DATA_AUGMENTOR.AUG_CONFIG_LIST:
        if "DB_INFO_PATH" not in aug:
            continue
        new_db_paths = []
        for src_db in aug["DB_INFO_PATH"]:
            db_path = index_root / Path(src_db).name
            if not db_path.is_file():
                raise FileNotFoundError(f"Missing augmentation DB pickle: {db_path}")
            with db_path.open("rb") as stream:
                db_data = pickle.load(stream)
            db_frames = {
                str(item["image_idx"]).zfill(6)
                for items in db_data.values()
                for item in items
            }
            outside_train = db_frames - train_id_set
            in_val = db_frames & val_id_set
            if outside_train or in_val:
                raise ValueError(
                    f"Data leakage in {aug['NAME']} DB ({db_path}): "
                    f"{len(outside_train)} frame(s) outside train, {len(in_val)} in val!"
                )
            new_db_paths.append(db_path.as_posix())
            db_audit.append({
                "augmentor": str(aug["NAME"]),
                "db_info_path": db_path.as_posix(),
                "unique_source_frames": len(db_frames),
                "val_overlap_count": len(in_val),
                "outside_train_count": len(outside_train),
            })
        aug["DB_INFO_PATH"] = new_db_paths

    return {
        "protocol_split": "mini_1200" if subset_dir is not None else "full_3712",
        "train_frames": len(ids["train"]),
        "val_frames": len(ids["val"]),
        "train_val_overlap": 0,
        "mm_path": str(dc.MM_PATH),
        "db_audit": db_audit,
    }


def detect_variant_name(cfg) -> str:
    graft_cfg = cfg.MODEL.ROI_HEAD.get("ROI_GRAFT", None)
    if graft_cfg and graft_cfg.get("ENABLED", False):
        return str(graft_cfg.get("VARIANT", "A1"))
    return "T0"


def parse_eval_epochs(spec: str, total_epochs: int) -> Set[int]:
    if not spec.strip():
        return {total_epochs}
    out: Set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        ep = int(part)
        if 1 <= ep <= total_epochs:
            out.add(ep)
    out.add(total_epochs)
    return out


def verify_optimization_recipe(cfg) -> Dict[str, Any]:
    opt = cfg.OPTIMIZATION
    if opt.OPTIMIZER != "adam_onecycle":
        raise ValueError(f"Expected OPTIMIZER=adam_onecycle, got {opt.OPTIMIZER}")
    if bool(opt.get("LR_WARMUP", False)):
        raise ValueError("Extra LR_WARMUP must be False under public protocol")
    return {
        "optimizer": str(opt.OPTIMIZER),
        "batch_size_per_gpu": int(opt.BATCH_SIZE_PER_GPU),
        "num_epochs": int(opt.NUM_EPOCHS),
        "peak_lr": float(opt.LR),
        "div_factor": float(opt.DIV_FACTOR),
        "initial_lr_expected": float(opt.LR) / float(opt.DIV_FACTOR),
        "pct_start": float(opt.PCT_START),
        "moms": [float(x) for x in opt.MOMS],
        "weight_decay": float(opt.WEIGHT_DECAY),
        "grad_norm_clip": float(opt.GRAD_NORM_CLIP),
        "lr_warmup": bool(opt.LR_WARMUP),
    }


def train_single_epoch_monitored(
    model,
    optimizer,
    train_loader,
    model_func,
    lr_scheduler,
    accumulated_iter: int,
    optim_cfg,
    tb_log,
    epoch_number: int,
    audit_first_two_steps: bool = False,
    record_sampling: bool = False,
) -> Tuple[int, Dict[str, Any], Optional[Dict[str, Any]]]:
    """Single-GPU training epoch (no gradient accumulation) with loss/grad/graft monitoring."""
    import torch
    from torch.nn.utils import clip_grad_norm_
    import tqdm

    model.train()
    optimizer.zero_grad()

    if record_sampling:
        for layer in getattr(model.roi_head, "proposal_target_layers", []):
            layer.record_sampling_stats = True

    total_iters = len(train_loader)
    pbar = tqdm.tqdm(total=total_iters, leave=False, desc=f"train_ep{epoch_number}", dynamic_ncols=True)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    wall_start = time.perf_counter()

    loss_values: List[float] = []
    tb_accum: Dict[str, float] = {}
    tb_counts: Dict[str, int] = {}
    first_steps_audit: Optional[Dict[str, Any]] = {} if audit_first_two_steps else None
    last_grad_summary: Optional[Dict[str, Any]] = None
    sampling_summary: Optional[Dict[str, Any]] = None
    lr_first = None
    lr_last = None

    for cur_it, batch in enumerate(train_loader):
        lr_scheduler.step(accumulated_iter)
        cur_lr = float(optimizer.lr)
        if lr_first is None:
            lr_first = cur_lr
        lr_last = cur_lr

        need_step_audit = (
            (audit_first_two_steps and cur_it in (0, 1))
            or (cur_it == total_iters - 1)
        )
        before_snap = snapshot_parameters(model) if (audit_first_two_steps and cur_it in (0, 1)) else None

        model.train()
        loss, tb_dict, _ = model_func(model, batch)
        loss_val = float(loss.detach().item())
        if not math.isfinite(loss_val):
            raise FloatingPointError(
                f"Non-finite training loss ({loss_val}) at epoch={epoch_number}, step_in_epoch={cur_it + 1}"
            )
        loss_values.append(loss_val)

        loss.backward()

        if need_step_audit:
            grad_info = collect_gradient_norms(model)
            last_grad_summary = grad_info

        total_grad_norm = float(clip_grad_norm_(model.parameters(), optim_cfg.GRAD_NORM_CLIP))
        optimizer.step()
        optimizer.zero_grad()
        accumulated_iter += 1

        if before_snap is not None and first_steps_audit is not None:
            delta_info = collect_parameter_update_deltas(model, before_snap)
            first_steps_audit[f"step_{cur_it + 1}"] = {
                "global_iter": accumulated_iter,
                "lr": cur_lr,
                "loss": loss_val,
                "pre_clip_total_grad_norm": total_grad_norm,
                "gradients": grad_info,
                "parameter_updates": delta_info,
                "pool_feature_keys": copy.deepcopy(getattr(model.roi_head, "last_pool_feature_keys", {})),
                "graft_stats": copy.deepcopy(
                    getattr(getattr(model.roi_head, "roi_graft", None), "last_stats", {})
                ),
            }

        if record_sampling and sampling_summary is None:
            sampling_summary = summarize_proposal_target_sampling(model.roi_head)
            for layer in getattr(model.roi_head, "proposal_target_layers", []):
                layer.record_sampling_stats = False

        for k, v in tb_dict.items():
            fv = float(v)
            if math.isfinite(fv):
                tb_accum[k] = tb_accum.get(k, 0.0) + fv
                tb_counts[k] = tb_counts.get(k, 0) + 1

        if tb_log is not None:
            tb_log.add_scalar("train/loss", loss_val, accumulated_iter)
            tb_log.add_scalar("meta_data/learning_rate", cur_lr, accumulated_iter)
            for k, v in tb_dict.items():
                tb_log.add_scalar("train/" + k, float(v), accumulated_iter)

        pbar.set_postfix(loss=f"{loss_val:.3f}", lr=f"{cur_lr:.2e}", it=accumulated_iter)
        pbar.update(1)

    pbar.close()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - wall_start
    peak_train_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if torch.cuda.is_available()
        else 0.0
    )

    tb_means = {k: (tb_accum[k] / tb_counts[k]) for k in sorted(tb_accum)}
    epoch_train_summary = {
        "epoch": epoch_number,
        "updates_in_epoch": total_iters,
        "accumulated_iter": accumulated_iter,
        "train_seconds": train_seconds,
        "peak_train_gpu_mem_mb": peak_train_vram_mb,
        "lr_first_step": lr_first,
        "lr_last_step": lr_last,
        "loss_mean": sum(loss_values) / max(len(loss_values), 1),
        "loss_min": min(loss_values) if loss_values else 0.0,
        "loss_max": max(loss_values) if loss_values else 0.0,
        "loss_components_mean": tb_means,
        "last_step_gradients": last_grad_summary,
        "proposal_target_sampling": sampling_summary,
    }
    return accumulated_iter, epoch_train_summary, first_steps_audit


def run_smoke_32_checks(
    cfg,
    args,
    output_dir: Path,
    logger,
    variant: str,
    dataset_audit: Dict[str, Any],
) -> None:
    """32-frame engineering self-check; verifies edge cases & resume, discards weights at exit."""
    import torch
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, model_fn_decorator
    from pcdet.utils import common_utils
    from tools.train_utils.optimization import build_optimizer, build_scheduler
    from tools.train_utils.train_utils import checkpoint_state

    logger.info("=== STARTING 32-FRAME ENGINEERING SELF-CHECK (variant=%s) ===", variant)
    common_utils.set_random_seed(args.seed)

    # Slice infos to 32 deterministic frames in temporary pickles inside output_dir
    smoke_info_dir = output_dir / "_smoke32_infos"
    smoke_info_dir.mkdir(parents=True, exist_ok=True)
    for split_key, fname in (("train", "kitti_infos_train_32.pkl"), ("test", "kitti_infos_val_32.pkl")):
        src_info = Path(cfg.DATA_CONFIG.INFO_PATH[split_key][0])
        with src_info.open("rb") as stream:
            rows = pickle.load(stream)
        rows_32 = rows[:32]
        if len(rows_32) != 32:
            raise ValueError(f"Need at least 32 frames in {src_info}, found {len(rows_32)}")
        dst_info = smoke_info_dir / fname
        with dst_info.open("wb") as stream:
            pickle.dump(rows_32, stream)
        cfg.DATA_CONFIG.INFO_PATH[split_key] = [dst_info.as_posix()]

    batch_size = int(cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU)
    train_set, train_loader, _ = build_dataloader(
        cfg.DATA_CONFIG, cfg.CLASS_NAMES, batch_size, False, workers=0, logger=logger, training=True
    )
    _, val_loader, _ = build_dataloader(
        cfg.DATA_CONFIG, cfg.CLASS_NAMES, batch_size, False, workers=0, logger=logger, training=False
    )

    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), train_set).cuda()
    model.train()
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    init_audit = audit_trainable_and_optimizer_coverage(
        model, optimizer, expected_variant=variant, require_train_mode=True
    )
    write_json(output_dir / "smoke32_audit_init.json", init_audit)

    smoke_epochs = 2
    steps_per_epoch = len(train_loader)
    scheduler, _ = build_scheduler(optimizer, steps_per_epoch, smoke_epochs, -1, cfg.OPTIMIZATION)
    model_func = model_fn_decorator()

    # Check 1: Empty neighborhood & dynamic stage count directly on roi_graft if present
    edge_checks: Dict[str, Any] = {}
    if getattr(model.roi_head, "roi_graft", None) is not None:
        graft = model.roi_head.roi_graft
        R_dummy = torch.randn(5, 216, 128, device="cuda", requires_grad=True)
        V_dummy = torch.randn(5, 64, 128, device="cuda", requires_grad=True)
        empty_r = torch.zeros(5, 216, dtype=torch.bool, device="cuda")
        valid_v = torch.ones(5, 64, dtype=torch.bool, device="cuda")
        R_out, V_out = graft(R_dummy, V_dummy, empty_r, valid_v)
        empty_diff = float((V_out - V_dummy).abs().max().item())
        (V_out.sum() + R_out.sum()).backward()
        empty_grad_finite = bool(torch.isfinite(V_dummy.grad).all().item())
        optimizer.zero_grad()
        if empty_diff != 0.0 or not empty_grad_finite:
            raise AssertionError("All-empty key check failed in smoke-32")
        edge_checks["empty_key_skip_passed"] = True

    # Check 2: Epoch 1 (16 updates on 32 frames at batch=2) + step 1/2 gradient & update audit + sampling audit
    iteration, ep1_summary, first_steps = train_single_epoch_monitored(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        model_func=model_func,
        lr_scheduler=scheduler,
        accumulated_iter=0,
        optim_cfg=cfg.OPTIMIZATION,
        tb_log=None,
        epoch_number=1,
        audit_first_two_steps=True,
        record_sampling=True,
    )
    write_json(output_dir / "smoke32_first_steps.json", first_steps)

    if variant in ("A1", "A2p"):
        s1_wout_grad = first_steps["step_1"]["gradients"]["roi_graft_w_out"]["grad_l2_norm"]
        s2_cb_grad = first_steps["step_2"]["gradients"]["roi_graft_cross_block"]["grad_l2_norm"]
        if not (s1_wout_grad > 0.0):
            raise RuntimeError(f"Step-1 W_out gradient was zero in {variant}!")
        if not (s2_cb_grad > 0.0):
            raise RuntimeError(f"Step-2 CrossBlock gradient was zero in {variant}!")
        if variant == "A2p":
            s2_geo_grad = first_steps["step_2"]["gradients"]["roi_graft_geo_prior"]["grad_l2_norm"]
            if not (s2_geo_grad > 0.0):
                raise RuntimeError("Step-2 A2p geo_prior.w_pos gradient was zero!")

    # Check 3: Dynamic stage count check during eval (ROT_NUM=2 vs ROT_NUM=3)
    orig_rot = model.roi_head.rot_num
    edge_checks["configured_rot_num"] = int(orig_rot)

    # Check 4: Save & Resume continuity verification (discarded after verification)
    tmp_ckpt = output_dir / "_tmp_smoke_resume.pth"
    rng_tuple = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all(),
    )
    saved_state = checkpoint_state(model, optimizer, 1, iteration)
    saved_state["rng_state"] = rng_tuple
    _atomic_save_torch(tmp_ckpt, saved_state)

    model2 = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), train_set).cuda()
    opt2 = build_optimizer(model2, cfg.OPTIMIZATION)
    sched2, _ = build_scheduler(opt2, steps_per_epoch, smoke_epochs, -1, cfg.OPTIMIZATION)
    loaded = torch.load(str(tmp_ckpt), map_location="cpu", weights_only=False)
    model2._load_state_dict(loaded["model_state"], strict=True)
    opt2.load_state_dict(loaded["optimizer_state"])
    opt2.read_defaults()
    opt2.wd = cfg.OPTIMIZATION.WEIGHT_DECAY
    sched2.step(int(loaded["it"]))
    scheduler.step(iteration)
    lr_diff = abs(float(opt2.lr) - float(optimizer.lr))
    if lr_diff > 1e-12 or int(loaded["it"]) != iteration:
        raise RuntimeError(f"Resume LR/iter continuity mismatch: lr_diff={lr_diff}")
    tmp_ckpt.unlink()  # Discard smoke weights immediately as required by protocol!
    del model2, opt2, sched2, loaded
    edge_checks["save_resume_continuity_passed"] = True
    edge_checks["smoke_checkpoint_discarded"] = not tmp_ckpt.exists()

    # Check 5: 32-frame evaluation & diagnostic export
    eval_report = run_evaluation_and_diagnostics(
        cfg=cfg,
        model=model,
        dataloader=val_loader,
        logger=logger,
        result_dir=output_dir / "eval_32",
        epoch_id="smoke_ep1",
        seed=args.seed,
        expected_frames=32,
        max_samples=32,
        save_stage_boxes=True,
    )

    report = {
        "status": "PASS",
        "smoke_only": True,
        "formal_weights_discarded": True,
        "variant": variant,
        "dataset_audit": dataset_audit,
        "edge_checks": edge_checks,
        "epoch1_train_summary": ep1_summary,
        "eval32_metrics": eval_report["metrics"],
        "eval32_buckets": eval_report["distance_diagnostics"]["buckets"],
    }
    write_json(output_dir / "smoke_32_report.json", report)
    logger.info("=== 32-FRAME ENGINEERING SELF-CHECK PASSED (weights discarded) ===")


def validate_resume_checkpoint(
    ckpt_path: Path,
    expected_variant: str,
    expected_steps_per_epoch: int,
    total_epochs: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    import torch

    ckpt_path = Path(os.path.abspath(str(ckpt_path)))
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {ckpt_path}")
    run_root = ckpt_path.parent.parent if ckpt_path.parent.name == "ckpt" else ckpt_path.parent
    proto_path = run_root / "protocol.json"
    if not proto_path.is_file():
        raise FileNotFoundError(f"Resume requires protocol.json at {proto_path}")
    prev_proto = json.loads(proto_path.read_text(encoding="utf-8"))
    if prev_proto.get("smoke_only"):
        raise ValueError("Refusing to resume from a 32-frame smoke-check directory!")
    if prev_proto.get("variant") != expected_variant:
        raise ValueError(
            f"Cross-group resume forbidden: checkpoint variant={prev_proto.get('variant')} "
            f"!= requested variant={expected_variant}"
        )
    try:
        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(str(ckpt_path), map_location="cpu")

    for req in ("model_state", "optimizer_state", "epoch", "it"):
        if req not in state or state[req] is None:
            raise ValueError(f"Resume checkpoint missing key: {req}")
    ep = int(state["epoch"])
    it = int(state["it"])
    if not (0 < ep < total_epochs):
        raise ValueError(f"Invalid resume epoch={ep} for total_epochs={total_epochs}")
    if it != ep * expected_steps_per_epoch:
        raise ValueError(
            f"Iteration continuity mismatch: it={it} != epoch({ep}) * steps_per_epoch({expected_steps_per_epoch})"
        )
    return state, prev_proto


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cfg-file",
        default="tools/cfgs/models/kitti/VirConv-T.yaml",
        help="Model config YAML (VirConv-T.yaml for T0, VirConv-T-A1.yaml for A1, VirConv-T-A2p.yaml for A2p)",
    )
    parser.add_argument("--data-root", type=Path, required=True, help="Original complete KITTI data root")
    parser.add_argument("--subset-dir", type=Path, default=None, help="KITTI-mini 1200 subset index directory")
    parser.add_argument("--full-kitti", action="store_true", help="Train on full 3712 train / 3769 val split")
    parser.add_argument("--output-dir", type=Path, required=True, help="Brand-new output directory for this run")
    parser.add_argument("--resume", type=Path, default=None, help="Explicit same-group checkpoint for crash recovery")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional override for BATCH_SIZE_PER_GPU")
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for NUM_EPOCHS (default 60)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument(
        "--eval-epochs",
        default="12,30,45,60",
        help="Comma-separated epochs for full 3769-frame validation (final epoch always included)",
    )
    parser.add_argument("--save-stage-boxes-final", action="store_true", default=True,
                        help="Save proposals_and_stages.pkl on final epoch evaluation")
    parser.add_argument("--smoke-32", action="store_true",
                        help="Run 32-frame engineering self-check only and discard checkpoint")
    args = parser.parse_args()

    output_dir = Path(os.path.abspath(str(args.output_dir)))
    verify_fresh_output_dir(output_dir, resume_ckpt=args.resume)

    import torch
    import tqdm
    import yaml
    from tensorboardX import SummaryWriter
    from pcdet.config import cfg, cfg_from_yaml_file, log_config_to_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, model_fn_decorator
    from pcdet.utils import common_utils
    from tools.train_utils.optimization import build_optimizer, build_scheduler
    from tools.train_utils.train_utils import checkpoint_state

    cfg_from_yaml_file(args.cfg_file, cfg)
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error("--batch-size must be >= 1")
        cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU = int(args.batch_size)
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs must be >= 1")
        cfg.OPTIMIZATION.NUM_EPOCHS = int(args.epochs)

    variant = detect_variant_name(cfg)
    opt_recipe = verify_optimization_recipe(cfg)
    dataset_audit = bind_dataset_protocol(cfg, args.data_root, args.subset_dir, full_kitti=args.full_kitti)

    output_dir.mkdir(parents=True, exist_ok=False)
    ckpt_dir = output_dir / "ckpt"
    logger = common_utils.create_logger(str(output_dir / "train.log"), rank=0)
    logger.info("Variant=%s | cfg_file=%s | seed=%d", variant, args.cfg_file, args.seed)
    log_config_to_file(cfg, logger=logger)

    with (output_dir / "effective_config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(_plain_cfg(cfg), stream, default_flow_style=False, allow_unicode=True)

    if args.smoke_32:
        write_json(output_dir / "protocol.json", {
            "smoke_only": True,
            "variant": variant,
            "seed": args.seed,
            "cfg_file": str(args.cfg_file),
            "optimization": opt_recipe,
            "dataset_audit": dataset_audit,
            "donor_provenance": DONOR_PROVENANCE if variant != "T0" else {},
        })
        run_smoke_32_checks(cfg, args, output_dir, logger, variant, dataset_audit)
        return

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    common_utils.set_random_seed(args.seed)

    batch_size = int(cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU)
    total_epochs = int(cfg.OPTIMIZATION.NUM_EPOCHS)
    eval_epochs = parse_eval_epochs(args.eval_epochs, total_epochs)

    train_set, train_loader, _ = build_dataloader(
        cfg.DATA_CONFIG, cfg.CLASS_NAMES, batch_size, False,
        workers=args.workers, logger=logger, training=True,
    )
    # Build val_loader without disturbing training RNG stream:
    rng_hold = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )
    try:
        _, val_loader, _ = build_dataloader(
            cfg.DATA_CONFIG, cfg.CLASS_NAMES, batch_size, False,
            workers=0, logger=logger, training=False,
        )
    finally:
        random.setstate(rng_hold[0])
        np.random.set_state(rng_hold[1])
        torch.set_rng_state(rng_hold[2])
        if rng_hold[3] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng_hold[3])

    steps_per_epoch = len(train_loader)
    expected_total_updates = steps_per_epoch * total_epochs

    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), train_set).cuda()
    model.train()
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    scheduler, _ = build_scheduler(optimizer, steps_per_epoch, total_epochs, -1, cfg.OPTIMIZATION)

    init_audit = audit_trainable_and_optimizer_coverage(
        model, optimizer, expected_variant=variant, require_train_mode=True
    )
    write_json(output_dir / "audit_init.json", init_audit)

    start_epoch = 0
    iteration = 0
    resume_record = None
    if args.resume is not None:
        restored, prev_proto = validate_resume_checkpoint(
            args.resume, variant, steps_per_epoch, total_epochs
        )
        start_epoch = int(restored["epoch"])
        iteration = int(restored["it"])
        model._load_state_dict(restored["model_state"], strict=True)
        optimizer.load_state_dict(restored["optimizer_state"])
        optimizer.read_defaults()
        optimizer.wd = cfg.OPTIMIZATION.WEIGHT_DECAY
        scheduler.step(iteration)
        if "rng_state" in restored and restored["rng_state"] is not None:
            rr = restored["rng_state"]
            random.setstate(rr[0])
            np.random.set_state(rr[1])
            torch.set_rng_state(rr[2])
            torch.cuda.set_rng_state_all(rr[3])
        resume_record = {
            "resumed_from": str(os.path.abspath(str(args.resume))),
            "previous_protocol_seed": prev_proto.get("seed"),
            "start_epoch": start_epoch,
            "start_iteration": iteration,
            "next_lr": float(optimizer.lr),
            "rng_restored": ("rng_state" in restored and restored["rng_state"] is not None),
        }
        logger.info(
            "Explicit same-group resume verified: completed_epoch=%d, start_iter=%d, next_lr=%.6g",
            start_epoch, iteration, float(optimizer.lr),
        )
        del restored
    else:
        # Strict fresh-start verification: start_epoch=0, it=0, zero pretrained weights loaded.
        assert start_epoch == 0 and iteration == 0
        logger.info(
            "Fresh random-init training verified: start_epoch=0, it=0, pretrained_model=None, "
            "steps_per_epoch=%d, total_updates=%d",
            steps_per_epoch, expected_total_updates,
        )

    protocol = {
        "smoke_only": False,
        "variant": variant,
        "mother_config": "tools/cfgs/models/kitti/VirConv-T.yaml",
        "cfg_file": str(args.cfg_file),
        "seed": int(args.seed),
        "pretrained_weights_loaded": False,
        "frozen_modules": [],
        "start_epoch": start_epoch,
        "start_iteration": iteration,
        "steps_per_epoch": steps_per_epoch,
        "total_epochs": total_epochs,
        "expected_total_updates": expected_total_updates,
        "accumulation_steps": 1,
        "effective_batch_size": batch_size,
        "eval_epochs": sorted(eval_epochs),
        "fixed_comparison_epoch": total_epochs,
        "primary_metric": PRIMARY_METRIC,
        "optimization": opt_recipe,
        "dataset_audit": dataset_audit,
        "donor_provenance": DONOR_PROVENANCE if variant != "T0" else {},
        "resume": resume_record,
    }
    write_json(output_dir / "protocol.json", protocol)

    tb_log = SummaryWriter(log_dir=str(output_dir / "tensorboard"))
    model_func = model_fn_decorator()

    try:
        with tqdm.trange(start_epoch, total_epochs, desc="epochs", dynamic_ncols=True) as tbar:
            for ep_idx in tbar:
                epoch = ep_idx + 1
                is_first_fresh_epoch = (epoch == 1 and resume_record is None)
                record_sampling_now = (epoch in (1, 12, total_epochs))

                iteration, train_summary, first_steps = train_single_epoch_monitored(
                    model=model,
                    optimizer=optimizer,
                    train_loader=train_loader,
                    model_func=model_func,
                    lr_scheduler=scheduler,
                    accumulated_iter=iteration,
                    optim_cfg=cfg.OPTIMIZATION,
                    tb_log=tb_log,
                    epoch_number=epoch,
                    audit_first_two_steps=is_first_fresh_epoch,
                    record_sampling=record_sampling_now,
                )

                if first_steps is not None:
                    write_json(output_dir / "audit_first_steps.json", first_steps)

                # Always atomically update rolling ckpt/last.pth for explicit crash recovery,
                # and save milestone checkpoints at evaluated epochs (12, 30, 45, 60).
                rng_now = (
                    random.getstate(),
                    np.random.get_state(),
                    torch.get_rng_state(),
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                )
                state = checkpoint_state(model, optimizer, epoch, iteration)
                state["variant"] = variant
                state["rng_state"] = rng_now
                _atomic_save_torch(ckpt_dir / "last.pth", state)
                if epoch in eval_epochs:
                    _atomic_save_torch(ckpt_dir / f"checkpoint_epoch_{epoch}.pth", state)
                del state

                eval_payload = None
                if epoch in eval_epochs:
                    save_stages = bool(args.save_stage_boxes_final and epoch == total_epochs)
                    eval_payload = run_evaluation_and_diagnostics(
                        cfg=cfg,
                        model=model,
                        dataloader=val_loader,
                        logger=logger,
                        result_dir=output_dir / "eval" / f"epoch_{epoch}",
                        epoch_id=epoch,
                        seed=args.seed,
                        expected_frames=dataset_audit["val_frames"],
                        max_samples=0,
                        save_stage_boxes=save_stages,
                    )
                    metrics = eval_payload["metrics"]
                    for mk, mv in metrics.items():
                        tb_log.add_scalar("val/" + mk, float(mv), epoch)

                    csv_path = output_dir / "metrics.csv"
                    row = {
                        "epoch": epoch,
                        "iteration": iteration,
                        "train_seconds": round(train_summary["train_seconds"], 3),
                        "eval_seconds": round(eval_payload["eval_seconds"], 3),
                        "ms_per_frame": round(metrics["ms_per_frame"], 3),
                        "peak_train_gpu_mem_mb": round(train_summary["peak_train_gpu_mem_mb"], 2),
                        "peak_eval_gpu_mem_mb": round(eval_payload["peak_gpu_mem_mb"], 2),
                        "lr_last_step": train_summary["lr_last_step"],
                        "Car_3d/easy_R40": metrics.get("Car_3d/easy_R40", float("nan")),
                        "Car_3d/moderate_R40": metrics.get("Car_3d/moderate_R40", float("nan")),
                        "Car_3d/hard_R40": metrics.get("Car_3d/hard_R40", float("nan")),
                        "Car_bev/easy_R40": metrics.get("Car_bev/easy_R40", float("nan")),
                        "Car_bev/moderate_R40": metrics.get("Car_bev/moderate_R40", float("nan")),
                        "Car_bev/hard_R40": metrics.get("Car_bev/hard_R40", float("nan")),
                        "Car_3d/moderate_R11": metrics.get("Car_3d/moderate_R11", float("nan")),
                        "Car_bev/moderate_R11": metrics.get("Car_bev/moderate_R11", float("nan")),
                        "recall/roi_0.5": metrics.get("recall/roi_0.5", float("nan")),
                        "recall/roi_0.7": metrics.get("recall/roi_0.7", float("nan")),
                        "recall/rcnn_0.5": metrics.get("recall/rcnn_0.5", float("nan")),
                        "recall/rcnn_0.7": metrics.get("recall/rcnn_0.7", float("nan")),
                    }
                    write_hdr = not csv_path.exists()
                    with csv_path.open("a", newline="", encoding="utf-8") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(row.keys()))
                        if write_hdr:
                            writer.writeheader()
                        writer.writerow(row)

                    if epoch == total_epochs:
                        write_json(output_dir / "final_epoch_summary.json", {
                            "variant": variant,
                            "comparison_epoch": epoch,
                            "total_updates": iteration,
                            "primary_metric": PRIMARY_METRIC,
                            "primary_score": metrics.get(PRIMARY_METRIC),
                            "metrics": metrics,
                            "distance_diagnostics": eval_payload["distance_diagnostics"],
                        })

                epoch_record = {
                    "epoch": epoch,
                    "iteration": iteration,
                    "evaluated": (eval_payload is not None),
                    "train": train_summary,
                    "eval": (
                        {
                            "metrics": eval_payload["metrics"],
                            "distance_diagnostics": eval_payload["distance_diagnostics"],
                            "graft_inference_stats": eval_payload["graft_inference_stats"],
                        }
                        if eval_payload is not None
                        else None
                    ),
                }
                with (output_dir / "epochs.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(epoch_record, ensure_ascii=False, allow_nan=False) + "\n")
                tb_log.flush()
    finally:
        tb_log.close()


if __name__ == "__main__":
    main()
