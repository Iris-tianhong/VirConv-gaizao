"""Full from-scratch 60+5 single-GPU training entry for VirConv-T encoder experiments (`enc_mini_s666`).

Implements §2.1, §2.2, §2.3, §6, and §8 of `docs/VirConvT_主干替换提示词_Seed666.md`:
1. Fixed training seed = 666; fixed KITTI-mini split (1,200 train / 3,769 val, split seed 1024).
2. Entire detector randomly initialized from epoch 0, step 0 (forbids loading pretrained/cross-group
   detector weights, forbids freezing any module or BatchNorm, forbids silent auto-resume).
3. Data RNG stream decoupled from model parameter initialization (`torch.Generator().manual_seed(666)`
   + deterministic worker seeding + pre/post `build_network` RNG isolation), recording first-batch
   frame IDs so every candidate architecture sees identical training frame order.
4. Phase 1 (Epochs 1-60): Native `adam_onecycle` (`LR=0.01`, `WD=0.01`, `PCT_START=0.4`, `DIV_FACTOR=10`,
   `MOMS=[0.95, 0.85]`, `GRAD_NORM_CLIP=10`) with discriminative LR/WD groups for LitePT attention
   (`ATTN_LR_MULT=0.1`, `ATTN_NORM_BIAS_WD=0.0`). Saves `ckpt/epoch_60.pth` and runs full 3,769-frame
   validation at Epoch 60.
5. Phase 2 (Epochs 61-65, +5 tail): Inherits Epoch-60 model weights AND optimizer Adam moments
   (`exp_avg`, `exp_avg_sq`), disables BOTH `gt_sampling` and `da_sampling` while keeping all other
   augmentations, and steps an independent cosine LR schedule from `0.0002` down to `0.000002`.
   Saves `ckpt/epoch_65.pth` and runs full 3,769-frame validation + batch=1 latency benchmark at
   Epoch 65 (primary ranking score).
6. Supports `--batch-size 4 --accumulation-steps 1` (RTX 4090 default, 300 updates/epoch) and
   `--batch-size 2 --accumulation-steps 2` (RTX 3080Ti 12GB, 600 microbatches -> 300 effective
   updates/epoch), advancing LR scheduler and gradient clipping strictly on effective updates.
7. Supports verified same-group resume (`--resume`) checking group name, configbackbone, and
   train/val ID SHA-256 hashes.
"""

import argparse
import copy
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from tools.experiments.enc_mini_s666.data_audit import (
    bind_and_verify_kitti_mini,
    resolve_subset_and_data_roots,
    sha256_of_file,
)
from tools.experiments.enc_mini_s666.evaluate_enc import run_enc_evaluation
from tools.experiments.enc_mini_s666.optim_audit import (
    MultiGroupCosineTailScheduler,
    MultiGroupOneCycleScheduler,
    audit_optimizer_and_model,
    build_enc_optimizer,
    build_tail_lr_multipliers,
    collect_subsystem_gradients,
    collect_subsystem_updates,
    snapshot_trainable_params,
)


PRIMARY_METRIC = "Car_3d/moderate_R40"


def _plain_obj(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _plain_obj(v) for k, v in val.items() if k != "_BASE_CONFIG_"}
    if isinstance(val, (list, tuple)):
        return [_plain_obj(x) for x in val]
    if isinstance(val, Path):
        return val.as_posix()
    return val


def _atomic_save_torch(path: Path, state: Dict[str, Any]) -> None:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, str(tmp), _use_new_zipfile_serialization=False)
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink()


def _git_commit_or_unknown(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def collect_environment_snapshot(repo_root: Path) -> Dict[str, Any]:
    import torch

    snap: Dict[str, Any] = {
        "timestamp": datetime.datetime.now().isoformat(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "git_commit": _git_commit_or_unknown(repo_root),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "ALL"),
        "numpy": np.__version__,
    }
    if torch.cuda.is_available():
        snap["gpu_name"] = torch.cuda.get_device_name(0)
        snap["gpu_capability"] = list(torch.cuda.get_device_capability(0))
        snap["gpu_total_memory_mb"] = round(
            torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 2), 1
        )
    for pkg in ("spconv", "cumm", "flash_attn", "torch_scatter", "triton", "timm", "einops", "numba"):
        try:
            mod = __import__(pkg)
            snap[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            snap[pkg] = "not_installed"
    return snap


def build_seeded_train_loader(
    dataset_cfg,
    class_names: List[str],
    batch_size: int,
    workers: int,
    seed: int,
    epoch_offset: int,
    logger,
):
    """Build KittiDatasetMM + DataLoader with independent generator so model init never shifts batches."""
    import torch
    from torch.utils.data import DataLoader
    from pcdet.datasets import __all__ as dataset_registry

    dataset = dataset_registry[dataset_cfg.DATASET](
        dataset_cfg=dataset_cfg,
        class_names=class_names,
        training=True,
        root_path=None,
        logger=logger,
    )

    gen = torch.Generator()
    gen.manual_seed(int(seed) + int(epoch_offset) * 10007)

    def _worker_init_fn(worker_id: int):
        w_seed = (int(seed) + int(epoch_offset) * 10007 + int(worker_id) * 97) % (2 ** 32 - 1)
        random.seed(w_seed)
        np.random.seed(w_seed)
        torch.manual_seed(w_seed)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        pin_memory=True,
        num_workers=workers,
        shuffle=True,
        collate_fn=dataset.collate_batch,
        drop_last=False,
        sampler=None,
        timeout=0,
        generator=gen,
        worker_init_fn=_worker_init_fn,
    )
    return dataset, loader


def parse_eval_epochs_spec(spec: str, main_epochs: int, total_epochs: int) -> Set[int]:
    epochs: Set[int] = {main_epochs, total_epochs}
    if not spec.strip():
        return epochs
    if spec.strip().lower() == "scheduled":
        for ep in range(1, total_epochs + 1):
            if ep > 40 or (25 < ep <= 40 and ep % 2 == 0):
                epochs.add(ep)
        return epochs
    if spec.strip().lower() == "all":
        return set(range(1, total_epochs + 1))
    for tok in spec.split(","):
        tok = tok.strip()
        if tok:
            ep = int(tok)
            if 1 <= ep <= total_epochs:
                epochs.add(ep)
    return epochs


def update_status_file(output_dir: Path, status: str, extra: Optional[Dict[str, Any]] = None) -> None:
    payload: Dict[str, Any] = {
        "status": status,
        "updated_at": datetime.datetime.now().isoformat(),
    }
    if extra:
        payload.update(extra)
    status_path = Path(output_dir) / "status.json"
    tmp = status_path.with_name("status.json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(tmp), str(status_path))


def train_one_epoch_enc(
    model,
    optimizer,
    train_loader,
    model_func,
    scheduler,
    phase_update_iter: int,
    global_update_iter: int,
    grad_norm_clip: float,
    accumulation_steps: int,
    epoch_num: int,
    phase_name: str,
    tb_log=None,
    audit_first_updates: int = 0,
) -> Tuple[int, int, Dict[str, Any]]:
    """Run one epoch advancing scheduler & gradient clipping strictly on effective updates."""
    import torch
    from torch.nn.utils import clip_grad_norm_
    import tqdm

    model.train()
    optimizer.zero_grad()

    total_micro = len(train_loader)
    if total_micro == 0:
        raise RuntimeError("Empty train_loader")

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    pbar = tqdm.tqdm(
        total=total_micro, leave=False, desc=f"{phase_name}_ep{epoch_num}", dynamic_ncols=True
    )

    losses: List[float] = []
    first_batch_ids: Optional[List[str]] = None
    step_audits: Dict[str, Any] = {}
    updates_done_in_epoch = 0
    pending_snap = None
    lr_first_group0 = None
    lr_last_group0 = None

    for micro_idx, batch in enumerate(train_loader):
        if first_batch_ids is None:
            raw_ids = batch.get("frame_id", [])
            first_batch_ids = [
                (x.decode("utf-8") if isinstance(x, bytes) else str(x)).zfill(6) for x in raw_ids
            ]

        window_start = (micro_idx // accumulation_steps) * accumulation_steps
        accus = min(accumulation_steps, total_micro - window_start)

        if micro_idx % accumulation_steps == 0:
            scheduler.step(phase_update_iter)
            lrs_now = scheduler.current_lrs()
            if lr_first_group0 is None:
                lr_first_group0 = lrs_now[0]
            lr_last_group0 = lrs_now[0]
            if updates_done_in_epoch < audit_first_updates:
                pending_snap = snapshot_trainable_params(model)
            else:
                pending_snap = None

        model.train()
        loss, tb_dict, _ = model_func(model, batch)
        loss_val = float(loss.detach().item())
        if not math.isfinite(loss_val):
            raise FloatingPointError(
                f"Non-finite loss={loss_val} at epoch={epoch_num}, micro_step={micro_idx + 1}"
            )
        losses.append(loss_val)

        scaled_loss = loss / float(accus)
        scaled_loss.backward()

        is_update_boundary = ((micro_idx + 1) % accumulation_steps == 0) or (
            micro_idx + 1 == total_micro
        )
        if is_update_boundary:
            grad_summary = None
            if pending_snap is not None or (micro_idx + 1 == total_micro):
                grad_summary = collect_subsystem_gradients(model)

            pre_clip_norm = float(clip_grad_norm_(model.parameters(), grad_norm_clip))
            if not math.isfinite(pre_clip_norm):
                raise FloatingPointError(
                    f"Non-finite gradient norm ({pre_clip_norm}) at epoch={epoch_num}, update={updates_done_in_epoch + 1}"
                )
            optimizer.step()
            optimizer.zero_grad()

            phase_update_iter += 1
            global_update_iter += 1
            updates_done_in_epoch += 1

            if pending_snap is not None:
                upd_summary = collect_subsystem_updates(model, pending_snap)
                step_audits[f"update_{updates_done_in_epoch}"] = {
                    "global_update_iter": global_update_iter,
                    "phase_update_iter": phase_update_iter,
                    "group_lrs": scheduler.current_lrs(),
                    "loss": loss_val,
                    "pre_clip_grad_norm": pre_clip_norm,
                    "gradients": grad_summary,
                    "parameter_updates": upd_summary,
                }
                pending_snap = None

            if tb_log is not None:
                tb_log.add_scalar("train/loss", loss_val, global_update_iter)
                for g_i, g_lr in enumerate(scheduler.current_lrs()):
                    tb_log.add_scalar(f"meta_data/lr_group{g_i}", g_lr, global_update_iter)
                for k, v in tb_dict.items():
                    if isinstance(v, (int, float)) and math.isfinite(float(v)):
                        tb_log.add_scalar(f"train/{k}", float(v), global_update_iter)

        pbar.update(1)

    pbar.close()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t_start
    peak_alloc_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
        if torch.cuda.is_available()
        else 0.0
    )
    peak_reserved_mb = (
        float(torch.cuda.max_memory_reserved() / (1024.0 ** 2))
        if torch.cuda.is_available()
        else 0.0
    )

    epoch_stats = {
        "epoch": epoch_num,
        "phase": phase_name,
        "micro_steps": total_micro,
        "effective_updates": updates_done_in_epoch,
        "global_update_iter": global_update_iter,
        "loss_mean": float(np.mean(losses)),
        "loss_first": float(losses[0]),
        "loss_last": float(losses[-1]),
        "lr_group0_first": lr_first_group0,
        "lr_group0_last": lr_last_group0,
        "group_lrs_end": scheduler.current_lrs(),
        "wall_seconds": wall_sec,
        "ms_per_effective_update": (wall_sec * 1000.0) / max(updates_done_in_epoch, 1),
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_reserved_mb,
        "first_batch_frame_ids": first_batch_ids or [],
        "step_audits": step_audits,
    }
    return phase_update_iter, global_update_iter, epoch_stats


def main():
    parser = argparse.ArgumentParser(description="From-scratch 60+5 Seed-666 training for VirConv-T encoders")
    parser.add_argument("--cfg-file", type=str, required=True)
    parser.add_argument("--group-id", type=str, default=None, help="Experiment ID, e.g. ENC_E3 (defaults to YAML stem)")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--subset-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=None, help="Micro-batch size per GPU (default: YAML=4; use 2 on 3080Ti)")
    parser.add_argument("--accumulation-steps", type=int, default=1, help="Gradient accumulation steps (use 2 with --batch-size 2)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--main-epochs", type=int, default=None, help="Override main OneCycle epochs (default: YAML 60)")
    parser.add_argument("--tail-epochs", type=int, default=None, help="Override no-paste tail epochs (default: YAML 5)")
    parser.add_argument(
        "--eval-epochs",
        type=str,
        default="60,65",
        help="Comma-separated epochs to evaluate (60 and final epoch always included), or 'scheduled' / 'all'",
    )
    parser.add_argument("--val-batch-size", type=int, default=2)
    parser.add_argument("--resume", type=Path, default=None, help="Explicit same-group checkpoint path for crash recovery")
    parser.add_argument("--dry-run", action="store_true", help="Audit config, data, and protocol, then exit without training")
    parser.add_argument("--allow-local-fallback", action="store_true", help="DEV ONLY: allow local PyTorch sparse fallback")
    args = parser.parse_args()

    if int(args.seed) != 666:
        raise ValueError(f"Seed-666 protocol forbids training seed != 666 (got {args.seed})")
    if args.accumulation_steps < 1:
        raise ValueError("--accumulation-steps must be >= 1")

    fallback_used = {}
    if args.allow_local_fallback:
        from tools.experiments.enc_mini_s666._local_sparse_fallback import install_exact_local_fallback

        fallback_used = install_exact_local_fallback()

    import torch
    import yaml
    from tensorboardX import SummaryWriter
    from pcdet.config import cfg, cfg_from_yaml_file, log_config_to_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, model_fn_decorator
    from pcdet.utils import common_utils

    cfg_path = Path(args.cfg_file)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    group_id = args.group_id or cfg_path.stem

    cfg_local = copy.deepcopy(cfg)
    cfg_from_yaml_file(str(cfg_path), cfg_local)

    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError("--batch-size must be >= 1")
        cfg_local.OPTIMIZATION.BATCH_SIZE_PER_GPU = int(args.batch_size)

    micro_batch = int(cfg_local.OPTIMIZATION.BATCH_SIZE_PER_GPU)
    eff_batch = micro_batch * int(args.accumulation_steps)

    main_epochs = int(args.main_epochs) if args.main_epochs is not None else int(cfg_local.OPTIMIZATION.NUM_EPOCHS)
    tail_cfg = dict(cfg_local.get("TAIL_FINETUNE", {}))
    tail_enabled = bool(tail_cfg.get("ENABLED", True))
    tail_epochs = (
        int(args.tail_epochs)
        if args.tail_epochs is not None
        else (int(tail_cfg.get("NUM_EPOCHS", 5)) if tail_enabled else 0)
    )
    total_epochs = main_epochs + tail_epochs
    eval_epochs = parse_eval_epochs_spec(args.eval_epochs, main_epochs=main_epochs, total_epochs=total_epochs)

    data_root, subset_dir = resolve_subset_and_data_roots(args.data_root, args.subset_dir)
    out_dir = Path(os.path.abspath(str(args.output_dir)))
    ckpt_dir = out_dir / "ckpt"

    # Anti-auto-resume guard (§2.3): refuse non-empty output_dir unless `--resume` is explicitly provided
    if args.resume is None:
        if out_dir.exists():
            existing = [p for p in out_dir.rglob("*") if p.is_file()]
            if existing:
                raise FileExistsError(
                    f"Output directory {out_dir} already exists with {len(existing)} file(s). "
                    "Refusing silent auto-resume or overwrite; choose a fresh directory or pass --resume."
                )
    else:
        args.resume = Path(os.path.abspath(str(args.resume)))
        if not args.resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")

    repo_root = Path(__file__).resolve().parents[3]
    env_snap = collect_environment_snapshot(repo_root)
    cfg_sha256 = sha256_of_file(cfg_path)

    if args.dry_run:
        bind_info = bind_and_verify_kitti_mini(cfg_local, data_root, subset_dir)
        bind_info.pop("train_ids", None)
        bind_info.pop("val_ids", None)
        dry_summary = {
            "dry_run": True,
            "group_id": group_id,
            "cfg_file": str(cfg_path),
            "cfg_sha256": cfg_sha256,
            "backbone_3d": str(cfg_local.MODEL.BACKBONE_3D.NAME),
            "seed": args.seed,
            "micro_batch_size": micro_batch,
            "accumulation_steps": args.accumulation_steps,
            "effective_batch_size": eff_batch,
            "main_epochs": main_epochs,
            "tail_epochs": tail_epochs,
            "total_epochs": total_epochs,
            "eval_epochs": sorted(eval_epochs),
            "output_dir": out_dir.as_posix(),
            "environment": env_snap,
            "data_binding": bind_info,
        }
        print(json.dumps(dry_summary, indent=2, ensure_ascii=False))
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    update_status_file(out_dir, "initializing", {"group_id": group_id, "cfg_file": str(cfg_path)})

    log_path = out_dir / f"log_train_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.txt"
    logger = common_utils.create_logger(str(log_path))
    logger.info("====================== ENC_MINI_S666 START (%s) ======================", group_id)
    logger.info("Command: %s", " ".join(sys.argv))
    logger.info("Environment snapshot: %s", json.dumps(env_snap, ensure_ascii=False))

    bind_info = bind_and_verify_kitti_mini(
        cfg_local, data_root, subset_dir, isolated_index_dir=out_dir / "isolated_indices"
    )
    train_ids = bind_info.pop("train_ids")
    val_ids = bind_info.pop("val_ids")
    (out_dir / "train_1200_ids.txt").write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    (out_dir / "val_3769_ids.txt").write_text("\n".join(val_ids) + "\n", encoding="utf-8")

    log_config_to_file(cfg_local, logger=logger)
    with (out_dir / "effective_config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(_plain_obj(cfg_local), stream, default_flow_style=False, allow_unicode=True)

    # 1. Seed RNG=666 and build train/val loaders
    common_utils.set_random_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_set_main, train_loader_main = build_seeded_train_loader(
        cfg_local.DATA_CONFIG,
        cfg_local.CLASS_NAMES,
        batch_size=micro_batch,
        workers=args.workers,
        seed=args.seed,
        epoch_offset=0,
        logger=logger,
    )
    # Build val loader without disturbing training RNG
    rng_before_val = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )
    _, val_loader, _ = build_dataloader(
        dataset_cfg=cfg_local.DATA_CONFIG,
        class_names=cfg_local.CLASS_NAMES,
        batch_size=args.val_batch_size,
        dist=False,
        workers=0,
        logger=logger,
        training=False,
    )
    random.setstate(rng_before_val[0])
    np.random.set_state(rng_before_val[1])
    torch.set_rng_state(rng_before_val[2])
    if rng_before_val[3] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_before_val[3])

    # 2. Isolate model initialization RNG so candidate parameter counts never alter data augmentation stream!
    data_rng_saved = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )
    common_utils.set_random_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model = build_network(
        model_cfg=copy.deepcopy(cfg_local.MODEL), num_class=len(cfg_local.CLASS_NAMES), dataset=train_set_main
    )
    model.cuda()
    model.train()

    # Restore decoupled data/training RNG stream
    random.setstate(data_rng_saved[0])
    np.random.set_state(data_rng_saved[1])
    torch.set_rng_state(data_rng_saved[2])
    if data_rng_saved[3] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(data_rng_saved[3])

    optimizer, optim_meta = build_enc_optimizer(model, cfg_local.OPTIMIZATION)
    coverage_audit = audit_optimizer_and_model(model, optimizer, require_train_mode=True)
    (out_dir / "audit_optimizer_coverage.json").write_text(
        json.dumps({"optimizer_groups": optim_meta, "coverage": coverage_audit}, indent=2),
        encoding="utf-8",
    )
    logger.info("Optimizer groups: %s", json.dumps(optim_meta))
    logger.info(
        "Optimizer coverage: %d/%d named params registered (%d trainable elements)",
        coverage_audit["optimizer_registered_tensors"],
        coverage_audit["total_named_parameters"],
        coverage_audit["total_trainable_numel"],
    )

    updates_per_epoch = (len(train_loader_main) + args.accumulation_steps - 1) // args.accumulation_steps
    main_total_updates = updates_per_epoch * max(main_epochs, 1)
    tail_total_updates = updates_per_epoch * max(tail_epochs, 1)

    main_scheduler = MultiGroupOneCycleScheduler(
        optimizer=optimizer,
        total_steps=main_total_updates,
        lr_max=float(cfg_local.OPTIMIZATION.LR),
        moms=list(cfg_local.OPTIMIZATION.MOMS),
        div_factor=float(cfg_local.OPTIMIZATION.DIV_FACTOR),
        pct_start=float(cfg_local.OPTIMIZATION.PCT_START),
        lr_multipliers=optim_meta["lr_multipliers"],
    )
    tail_lr_mults = build_tail_lr_multipliers(optim_meta, tail_cfg)
    tail_scheduler = (
        MultiGroupCosineTailScheduler(
            optimizer=optimizer,
            total_tail_steps=tail_total_updates,
            lr_start=float(tail_cfg.get("LR_START", 0.0002)),
            lr_end=float(tail_cfg.get("LR_END", 0.000002)),
            momentum_beta1=float(tail_cfg.get("MOMENTUM_BETA1", 0.85)),
            lr_multipliers=tail_lr_mults,
        )
        if tail_epochs > 0
        else None
    )
    # Re-initialize main scheduler step 0 after constructing tail_scheduler (which touched optimizer.lr)
    main_scheduler.step(0)

    protocol = {
        "group_id": group_id,
        "cfg_file": str(cfg_path),
        "cfg_sha256": cfg_sha256,
        "backbone_3d": str(cfg_local.MODEL.BACKBONE_3D.NAME),
        "seed": args.seed,
        "split_seed_source": 1024,
        "micro_batch_size": micro_batch,
        "accumulation_steps": int(args.accumulation_steps),
        "effective_batch_size": eff_batch,
        "updates_per_epoch": updates_per_epoch,
        "main_epochs": main_epochs,
        "main_total_updates": main_total_updates,
        "tail_epochs": tail_epochs,
        "tail_total_updates": tail_total_updates,
        "tail_disable_aug_list": list(tail_cfg.get("DISABLE_AUG_LIST", ["placeholder", "gt_sampling", "da_sampling"])),
        "tail_inherit_optimizer_moments": True,
        "tail_lr_range": [float(tail_cfg.get("LR_START", 0.0002)), float(tail_cfg.get("LR_END", 0.000002))],
        "tail_lr_multipliers": tail_lr_mults,
        "eval_epochs": sorted(eval_epochs),
        "primary_ranking_epoch": total_epochs,
        "primary_metric": PRIMARY_METRIC,
        "local_fallback_modules": fallback_used,
        "environment": env_snap,
        "data_binding": bind_info,
        "optimizer_groups": optim_meta,
    }
    (out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")

    start_epoch = 0
    global_update_iter = 0
    best_diag: Optional[Dict[str, Any]] = None
    epoch_eval_records: Dict[int, Dict[str, Any]] = {}

    if args.resume is not None:
        try:
            ckpt = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(str(args.resume), map_location="cpu")

        meta = ckpt.get("protocol_guard", {})
        if meta.get("group_id") != group_id:
            raise ValueError(
                f"Cross-group resume forbidden! Checkpoint group_id={meta.get('group_id')!r} != current {group_id!r}"
            )
        if meta.get("backbone_3d") != str(cfg_local.MODEL.BACKBONE_3D.NAME):
            raise ValueError(
                f"Backbone mismatch on resume: {meta.get('backbone_3d')} != {cfg_local.MODEL.BACKBONE_3D.NAME}"
            )
        if meta.get("train_ids_sha256") != bind_info["train_ids_sha256"] or meta.get("val_ids_sha256") != bind_info["val_ids_sha256"]:
            raise ValueError("Dataset train/val ID SHA-256 mismatch on resume!")

        start_epoch = int(ckpt["epoch"])
        global_update_iter = int(ckpt["it"])
        model.load_state_dict(ckpt["model_state"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        optimizer.read_defaults()
        optimizer.wd = optim_meta["weight_decays"] if len(optim_meta["weight_decays"]) > 1 else optim_meta["weight_decays"][0]
        best_diag = ckpt.get("best_diagnostic", None)
        epoch_eval_records = {int(k): v for k, v in ckpt.get("epoch_eval_records", {}).items()}

        if "rng_state" in ckpt and ckpt["rng_state"] is not None:
            rs = ckpt["rng_state"]
            random.setstate(rs[0])
            np.random.set_state(rs[1])
            torch.set_rng_state(rs[2])
            if rs[3] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rs[3])
        logger.info("Resumed same-group checkpoint %s at completed epoch=%d, global_iter=%d", args.resume, start_epoch, global_update_iter)
        del ckpt
    else:
        assert start_epoch == 0 and global_update_iter == 0, "Initial launch must start at epoch=0, iter=0"

    tb_log = SummaryWriter(log_dir=str(out_dir / "tensorboard"))
    model_func = model_fn_decorator()
    tail_loader_cache = None

    update_status_file(
        out_dir,
        "training",
        {"group_id": group_id, "start_epoch": start_epoch, "total_epochs": total_epochs},
    )

    try:
        for epoch_idx in range(start_epoch, total_epochs):
            epoch_num = epoch_idx + 1
            in_tail = epoch_num > main_epochs

            if not in_tail:
                phase_name = "main_onecycle"
                active_scheduler = main_scheduler
                phase_iter = epoch_idx * updates_per_epoch
                grad_clip = float(cfg_local.OPTIMIZATION.GRAD_NORM_CLIP)
                _, cur_train_loader = build_seeded_train_loader(
                    cfg_local.DATA_CONFIG,
                    cfg_local.CLASS_NAMES,
                    batch_size=micro_batch,
                    workers=args.workers,
                    seed=args.seed,
                    epoch_offset=epoch_idx,
                    logger=logger if epoch_idx == 0 else None,
                )
            else:
                phase_name = "tail_no_paste"
                if tail_scheduler is None:
                    raise RuntimeError("Entered tail phase without tail_scheduler")
                active_scheduler = tail_scheduler
                phase_iter = (epoch_idx - main_epochs) * updates_per_epoch
                grad_clip = float(tail_cfg.get("GRAD_NORM_CLIP", cfg_local.OPTIMIZATION.GRAD_NORM_CLIP))

                cfg_tail_data = copy.deepcopy(cfg_local.DATA_CONFIG)
                cfg_tail_data.DATA_AUGMENTOR.DISABLE_AUG_LIST = list(
                    tail_cfg.get("DISABLE_AUG_LIST", ["placeholder", "gt_sampling", "da_sampling"])
                )
                if tail_loader_cache is None:
                    logger.info(
                        "=== Transitioning to 5-epoch Tail Finetune (Epoch %d..%d): inherited Adam moments, disabled=%s, cosine LR %g -> %g ===",
                        main_epochs + 1,
                        total_epochs,
                        cfg_tail_data.DATA_AUGMENTOR.DISABLE_AUG_LIST,
                        tail_scheduler.lr_start,
                        tail_scheduler.lr_end,
                    )
                    tail_loader_cache = True
                _, cur_train_loader = build_seeded_train_loader(
                    cfg_tail_data,
                    cfg_local.CLASS_NAMES,
                    batch_size=micro_batch,
                    workers=args.workers,
                    seed=args.seed,
                    epoch_offset=epoch_idx,
                    logger=logger if epoch_num == main_epochs + 1 else None,
                )

            audit_n = 2 if (epoch_num == 1 and global_update_iter == 0) else 0
            _, global_update_iter, ep_stats = train_one_epoch_enc(
                model=model,
                optimizer=optimizer,
                train_loader=cur_train_loader,
                model_func=model_func,
                scheduler=active_scheduler,
                phase_update_iter=phase_iter,
                global_update_iter=global_update_iter,
                grad_norm_clip=grad_clip,
                accumulation_steps=args.accumulation_steps,
                epoch_num=epoch_num,
                phase_name=phase_name,
                tb_log=tb_log,
                audit_first_updates=audit_n,
            )

            if audit_n > 0 and ep_stats["step_audits"]:
                (out_dir / "audit_first_updates.json").write_text(
                    json.dumps(
                        {
                            "first_batch_frame_ids": ep_stats["first_batch_frame_ids"],
                            "updates": ep_stats["step_audits"],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                logger.info("First batch frame IDs: %s", ep_stats["first_batch_frame_ids"])

            logger.info(
                "Epoch %d/%d [%s] | updates=%d (global=%d) | loss=%.4f | lr0=%.6g | peak_vram=%.1f MB | %.1fs",
                epoch_num,
                total_epochs,
                phase_name,
                ep_stats["effective_updates"],
                global_update_iter,
                ep_stats["loss_mean"],
                ep_stats["lr_group0_last"] or 0.0,
                ep_stats["peak_allocated_mb"],
                ep_stats["wall_seconds"],
            )

            eval_summary = None
            if epoch_num in eval_epochs:
                is_final_ep = epoch_num == total_epochs
                is_main_end = epoch_num == main_epochs
                eval_dir = out_dir / "eval" / f"epoch_{epoch_num}"
                eval_summary = run_enc_evaluation(
                    cfg=cfg_local,
                    model=model,
                    val_loader=val_loader,
                    result_dir=eval_dir,
                    epoch_label=epoch_num,
                    seed=args.seed,
                    expected_frames=3769,
                    save_predictions=(is_main_end or is_final_ep),
                    measure_latency=is_final_ep,
                    logger=logger,
                )
                mod_score = eval_summary["car_3d_ap_r40_iou070"]["moderate"]
                epoch_eval_records[epoch_num] = {
                    "car_3d_ap_r40_iou070": eval_summary["car_3d_ap_r40_iou070"],
                    "rpn_recall_07": eval_summary["rpn_recall_07"],
                    "refined_recall_07": eval_summary["refined_recall_07"],
                    "final_post_nms_recall_07": eval_summary["final_post_nms_recall_07"],
                    "eval_peak_allocated_mb": eval_summary["eval_peak_allocated_mb"],
                    "batch1_latency": eval_summary["batch1_latency"],
                }
                if best_diag is None or mod_score > best_diag["score"]:
                    best_diag = {
                        "epoch": epoch_num,
                        "metric": PRIMARY_METRIC,
                        "score": mod_score,
                        "note": "diagnostic_only_ranking_uses_epoch_65",
                    }
                    (out_dir / "best_diagnostic.json").write_text(
                        json.dumps(best_diag, indent=2), encoding="utf-8"
                    )

                for mk, mv in eval_summary["all_kitti_metrics"].items():
                    tb_log.add_scalar(f"val/{mk}", float(mv), epoch_num)
                tb_log.add_scalar("val/rpn_recall_07", eval_summary["rpn_recall_07"], epoch_num)
                tb_log.add_scalar("val/refined_recall_07", eval_summary["refined_recall_07"], epoch_num)

                csv_path = out_dir / "metrics.csv"
                row = {
                    "epoch": epoch_num,
                    "phase": phase_name,
                    "Car_3d_easy_R40": eval_summary["car_3d_ap_r40_iou070"]["easy"],
                    "Car_3d_moderate_R40": eval_summary["car_3d_ap_r40_iou070"]["moderate"],
                    "Car_3d_hard_R40": eval_summary["car_3d_ap_r40_iou070"]["hard"],
                    "rpn_recall_07": eval_summary["rpn_recall_07"],
                    "refined_recall_07": eval_summary["refined_recall_07"],
                    "train_peak_vram_mb": ep_stats["peak_allocated_mb"],
                    "train_seconds": ep_stats["wall_seconds"],
                    "eval_seconds": eval_summary["eval_wall_seconds"],
                }
                write_hdr = not csv_path.exists()
                with csv_path.open("a", newline="", encoding="utf-8") as cstream:
                    writer = csv.DictWriter(cstream, fieldnames=list(row.keys()))
                    if write_hdr:
                        writer.writeheader()
                    writer.writerow(row)

            # Save `last.pth`, plus permanent `epoch_60.pth` and `epoch_65.pth` (or main_epochs / total_epochs)
            ckpt_state = {
                "epoch": epoch_num,
                "it": global_update_iter,
                "phase": phase_name,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_diagnostic": best_diag,
                "epoch_eval_records": epoch_eval_records,
                "protocol_guard": {
                    "group_id": group_id,
                    "cfg_sha256": cfg_sha256,
                    "backbone_3d": str(cfg_local.MODEL.BACKBONE_3D.NAME),
                    "train_ids_sha256": bind_info["train_ids_sha256"],
                    "val_ids_sha256": bind_info["val_ids_sha256"],
                },
                "rng_state": (
                    random.getstate(),
                    np.random.get_state(),
                    torch.get_rng_state(),
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                ),
            }
            _atomic_save_torch(ckpt_dir / "last.pth", ckpt_state)
            if epoch_num == main_epochs:
                _atomic_save_torch(ckpt_dir / f"epoch_{main_epochs}.pth", ckpt_state)
            if epoch_num == total_epochs:
                _atomic_save_torch(ckpt_dir / f"epoch_{total_epochs}.pth", ckpt_state)
            del ckpt_state

            ep_log_entry = dict(ep_stats)
            ep_log_entry.pop("step_audits", None)
            if eval_summary is not None:
                ep_log_entry["eval"] = epoch_eval_records[epoch_num]
            with (out_dir / "epochs.jsonl").open("a", encoding="utf-8") as jstream:
                jstream.write(json.dumps(ep_log_entry, ensure_ascii=False) + "\n")
            tb_log.flush()

        # Write final machine-readable experiment summary (`summary_metrics.json`)
        final_summary = {
            "group_id": group_id,
            "status": "evaluated",
            "backbone_3d": str(cfg_local.MODEL.BACKBONE_3D.NAME),
            "seed": args.seed,
            "main_epochs": main_epochs,
            "tail_epochs": tail_epochs,
            "total_epochs": total_epochs,
            "epoch_60": epoch_eval_records.get(main_epochs),
            "epoch_65": epoch_eval_records.get(total_epochs),
            "diagnostic_best": best_diag,
        }
        (out_dir / "summary_metrics.json").write_text(
            json.dumps(final_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        update_status_file(out_dir, "evaluated", {"group_id": group_id, "summary": final_summary})
        logger.info("====================== ENC_MINI_S666 COMPLETE (%s) ======================", group_id)
    except Exception as exc:
        update_status_file(
            out_dir,
            "blocked",
            {"group_id": group_id, "error_type": type(exc).__name__, "error": str(exc)},
        )
        raise
    finally:
        tb_log.close()


if __name__ == "__main__":
    main()
