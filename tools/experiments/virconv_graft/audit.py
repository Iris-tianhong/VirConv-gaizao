"""Engineering & scientific protocol audits for VirConv-T x FlexGlue x DFormerv2.

Covers:
1. Anti-accidental-resume & zero-pretrained-weight verification (start_epoch=0, it=0).
2. Full trainable parameter, BatchNorm train-state, and leaf-based flatten_model
   optimizer coverage audit (explicitly annotating parameterless MeanVFE / HeightCompression
   and checking direct geometric parameters such as RectGeoPriorGen.w_pos).
3. Per-subsystem gradient norm and post-step parameter delta verification across
   Step 1 (zero-initialized W_out receives gradient & becomes non-zero) and
   Step 2 (internal CrossBlock QK/V/FFN, r_proj/v_proj, and w_pos receive gradients & update).
4. ProposalTargetLayer sampled_inds parent-index / duplicate / cross-GT diagnostics.
"""

from collections import OrderedDict
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn


BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)

# Historical non-leaf PyTorch MultiheadAttention parameters in original TEDMHead.CrossAttention.
# Original OpenPCDet flatten_model (tools/train_utils/optimization/__init__.py L32) collects
# parameters from leaf modules only; nn.MultiheadAttention has child `out_proj` plus direct
# `in_proj_weight` and `in_proj_bias`. Verified in existing T0 checkpoints (281/285 params).
LEGACY_TED_MHA_DIRECT_PARAMS = frozenset({
    "roi_head.cross_attention_layers.0.att.in_proj_weight",
    "roi_head.cross_attention_layers.0.att.in_proj_bias",
    "roi_head.cross_attention_layers_mm.0.att.in_proj_weight",
    "roi_head.cross_attention_layers_mm.0.att.in_proj_bias",
})


def classify_param_subsystem(name: str) -> str:
    """Map a Detector3D parameter name to its logical subsystem for gradient/update audits."""
    if name.startswith("vfe."):
        return "vfe"
    if name.startswith("backbone_3d.vir_conv"):
        return "backbone_3d_mm"
    if name.startswith("backbone_3d."):
        return "backbone_3d_real"
    if name.startswith("map_to_bev_module."):
        return "map_to_bev"
    if name.startswith("backbone_2d."):
        return "backbone_2d"
    if name.startswith("dense_head."):
        return "dense_head"
    if name.startswith("roi_head.roi_graft.w_out"):
        return "roi_graft_w_out"
    if name.startswith("roi_head.roi_graft.cross_block"):
        return "roi_graft_cross_block"
    if name.startswith("roi_head.roi_graft.geo_prior"):
        return "roi_graft_geo_prior"
    if name.startswith("roi_head.roi_graft."):
        return "roi_graft_in_proj"
    if name.startswith("roi_head."):
        return "roi_head_base"
    return "other"


def verify_fresh_output_dir(output_dir: Path, resume_ckpt: Optional[Path] = None) -> None:
    """Enforce fresh output directory on initial run; never delete existing files."""
    output_dir = Path(output_dir)
    if resume_ckpt is not None:
        if not Path(resume_ckpt).is_file():
            raise FileNotFoundError(f"Explicit resume checkpoint not found: {resume_ckpt}")
    if output_dir.exists():
        existing_ckpts = list(output_dir.rglob("*.pth"))
        existing_files = [p for p in output_dir.rglob("*") if p.is_file()]
        if existing_ckpts or existing_files:
            raise FileExistsError(
                f"Output directory '{output_dir}' already exists and contains {len(existing_files)} "
                f"file(s) ({len(existing_ckpts)} .pth checkpoint(s)). Refusing to auto-resume or "
                f"overwrite; choose a brand-new output directory."
            )


def audit_trainable_and_optimizer_coverage(
    model: nn.Module,
    optimizer: Any,
    expected_variant: Optional[str] = None,
    allow_legacy_mha_unflattened: bool = True,
    require_train_mode: bool = True,
) -> Dict[str, Any]:
    """Audit that no layers/BNs are frozen and all expected parameters are in optimizer."""
    if require_train_mode and not model.training:
        raise RuntimeError("Model must be in .train() mode before running training coverage audit")

    # 1. Check parameterless modules explicitly (e.g. MeanVFE, HeightCompression).
    parameterless_modules: List[str] = []
    for top_name in ("vfe", "backbone_3d", "map_to_bev_module", "backbone_2d", "dense_head", "roi_head"):
        sub = getattr(model, top_name, None)
        if sub is None:
            continue
        sub_params = list(sub.parameters())
        if len(sub_params) == 0:
            parameterless_modules.append(f"{top_name} ({type(sub).__name__}: 0 parameters)")

    # 2. Check frozen parameters (none allowed!).
    frozen_params: List[str] = []
    all_named_params: OrderedDict[str, nn.Parameter] = OrderedDict()
    param_id_to_name: Dict[int, str] = {}
    subsystem_param_counts: Dict[str, int] = {}
    subsystem_numel_counts: Dict[str, int] = {}

    for name, param in model.named_parameters():
        all_named_params[name] = param
        param_id_to_name[id(param)] = name
        if not param.requires_grad:
            frozen_params.append(name)
        subsys = classify_param_subsystem(name)
        subsystem_param_counts[subsys] = subsystem_param_counts.get(subsys, 0) + 1
        subsystem_numel_counts[subsys] = subsystem_numel_counts.get(subsys, 0) + int(param.numel())

    if frozen_params:
        raise RuntimeError(
            f"Frozen parameters detected (forbidden in full-detector training): {frozen_params}"
        )

    # 3. Check BatchNorm modules (none frozen / none stuck in eval mode during training).
    bn_count = 0
    bn_not_training: List[str] = []
    bn_frozen_affine: List[str] = []
    for mod_name, mod in model.named_modules():
        if isinstance(mod, BN_TYPES):
            bn_count += 1
            if require_train_mode and not mod.training:
                bn_not_training.append(mod_name)
            if mod.affine:
                if (mod.weight is not None and not mod.weight.requires_grad) or (
                    mod.bias is not None and not mod.bias.requires_grad
                ):
                    bn_frozen_affine.append(mod_name)

    if bn_not_training or bn_frozen_affine:
        raise RuntimeError(
            f"BatchNorm freeze/eval violation: eval_mode={bn_not_training}, frozen_affine={bn_frozen_affine}"
        )

    # 4. Inspect optimizer parameter IDs vs model trainable parameter IDs.
    raw_opt = getattr(optimizer, "opt", optimizer)
    opt_param_ids: List[int] = []
    duplicate_opt_names: List[str] = []
    unknown_opt_ids: List[int] = []
    seen_opt_ids: Set[int] = set()

    for pg in raw_opt.param_groups:
        for p in pg["params"]:
            pid = id(p)
            opt_param_ids.append(pid)
            if pid in seen_opt_ids:
                duplicate_opt_names.append(param_id_to_name.get(pid, f"unknown_id_{pid}"))
            seen_opt_ids.add(pid)
            if pid not in param_id_to_name:
                unknown_opt_ids.append(pid)

    if duplicate_opt_names:
        raise RuntimeError(f"Duplicate parameters in optimizer param_groups: {duplicate_opt_names}")
    if unknown_opt_ids:
        raise RuntimeError(f"Optimizer contains {len(unknown_opt_ids)} parameter(s) not in model")

    missing_names = [
        name for name, p in all_named_params.items() if id(p) not in seen_opt_ids
    ]
    missing_graft = [n for n in missing_names if "roi_graft" in n]
    if missing_graft:
        raise RuntimeError(
            f"CRITICAL: New roi_graft parameters missing from optimizer (check leaf module rule): {missing_graft}"
        )

    unexpected_missing = [
        n for n in missing_names
        if not (allow_legacy_mha_unflattened and n in LEGACY_TED_MHA_DIRECT_PARAMS)
    ]
    if unexpected_missing:
        raise RuntimeError(
            f"Trainable detector parameters missing from optimizer: {unexpected_missing}"
        )

    # 5. Variant-specific graft checks (zero-init W_out, w_pos presence in A2p).
    roi_head = getattr(model, "roi_head", None)
    roi_graft = getattr(roi_head, "roi_graft", None) if roi_head is not None else None
    graft_info: Dict[str, Any] = {"enabled": roi_graft is not None}
    if expected_variant in ("A1", "A2p"):
        if roi_graft is None:
            raise RuntimeError(f"Expected ROI_GRAFT variant {expected_variant}, got roi_graft=None")
        if roi_graft.variant != expected_variant:
            raise RuntimeError(f"Expected ROI_GRAFT variant {expected_variant}, got {roi_graft.variant}")
        w_out_max = float(
            max(roi_graft.w_out.weight.detach().abs().max().item(),
                roi_graft.w_out.bias.detach().abs().max().item())
        )
        graft_info.update({
            "variant": roi_graft.variant,
            "w_out_zero_initialized": (w_out_max == 0.0),
            "w_out_max_abs_init": w_out_max,
            "graft_tensor_count": sum(1 for n in all_named_params if "roi_graft" in n),
            "graft_param_numel": sum(int(p.numel()) for n, p in all_named_params.items() if "roi_graft" in n),
        })
        if expected_variant == "A2p":
            if roi_graft.geo_prior is None or id(roi_graft.geo_prior.w_pos) not in seen_opt_ids:
                raise RuntimeError("A2p geo_prior.w_pos is missing or not registered in optimizer")
            graft_info["w_pos_init"] = float(roi_graft.geo_prior.w_pos.detach().item())
            graft_info["pos_decay_base_shape"] = list(roi_graft.geo_prior.pos_decay_base.shape)
    elif expected_variant in ("T0", None) and roi_graft is not None and expected_variant == "T0":
        raise RuntimeError("T0 baseline must have roi_graft=None")

    return {
        "total_named_parameters": len(all_named_params),
        "total_parameter_numel": sum(int(p.numel()) for p in all_named_params.values()),
        "optimizer_param_tensors": len(opt_param_ids),
        "optimizer_param_groups": [len(pg["params"]) for pg in raw_opt.param_groups],
        "frozen_parameters": frozen_params,
        "bn_module_count": bn_count,
        "bn_all_training_mode": (len(bn_not_training) == 0),
        "parameterless_modules": parameterless_modules,
        "legacy_unflattened_mha_params": [n for n in missing_names if n in LEGACY_TED_MHA_DIRECT_PARAMS],
        "unexpected_missing_params": unexpected_missing,
        "duplicate_optimizer_params": duplicate_opt_names,
        "subsystem_tensor_counts": subsystem_param_counts,
        "subsystem_numel_counts": subsystem_numel_counts,
        "graft_audit": graft_info,
    }


@torch.no_grad()
def snapshot_parameters(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Take a detached CPU float32 copy of every trainable parameter for update verification."""
    return {
        name: param.detach().float().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


@torch.no_grad()
def collect_gradient_norms(model: nn.Module) -> Dict[str, Dict[str, Any]]:
    """Summarize gradient L2 norms, max abs values, and finiteness per subsystem."""
    by_subsys: Dict[str, Dict[str, Any]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name in LEGACY_TED_MHA_DIRECT_PARAMS:
            continue
        subsys = classify_param_subsystem(name)
        entry = by_subsys.setdefault(subsys, {
            "tensor_total": 0,
            "tensor_with_grad": 0,
            "tensor_nonzero_grad": 0,
            "grad_sq_sum": 0.0,
            "grad_max_abs": 0.0,
            "all_finite": True,
        })
        entry["tensor_total"] += 1
        if param.grad is not None:
            g = param.grad.detach().float()
            entry["tensor_with_grad"] += 1
            finite = bool(torch.isfinite(g).all().item())
            entry["all_finite"] = entry["all_finite"] and finite
            if finite and g.numel() > 0:
                sq = float((g * g).sum().item())
                mx = float(g.abs().max().item())
                entry["grad_sq_sum"] += sq
                entry["grad_max_abs"] = max(entry["grad_max_abs"], mx)
                if mx > 0.0:
                    entry["tensor_nonzero_grad"] += 1

    summary: Dict[str, Dict[str, Any]] = {}
    for subsys, entry in sorted(by_subsys.items()):
        summary[subsys] = {
            "tensor_total": entry["tensor_total"],
            "tensor_with_grad": entry["tensor_with_grad"],
            "tensor_nonzero_grad": entry["tensor_nonzero_grad"],
            "grad_l2_norm": math.sqrt(entry["grad_sq_sum"]),
            "grad_max_abs": entry["grad_max_abs"],
            "all_finite": entry["all_finite"],
        }
    return summary


@torch.no_grad()
def collect_parameter_update_deltas(
    model: nn.Module,
    before_snapshot: Dict[str, torch.Tensor],
) -> Dict[str, Dict[str, Any]]:
    """Measure actual parameter changes ||theta_after - theta_before||_2 per subsystem."""
    by_subsys: Dict[str, Dict[str, Any]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad or name not in before_snapshot:
            continue
        if name in LEGACY_TED_MHA_DIRECT_PARAMS:
            continue
        subsys = classify_param_subsystem(name)
        entry = by_subsys.setdefault(subsys, {
            "tensor_total": 0,
            "tensor_updated": 0,
            "delta_sq_sum": 0.0,
            "delta_max_abs": 0.0,
        })
        entry["tensor_total"] += 1
        diff = param.detach().float().cpu() - before_snapshot[name]
        mx = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
        sq = float((diff * diff).sum().item()) if diff.numel() > 0 else 0.0
        entry["delta_sq_sum"] += sq
        entry["delta_max_abs"] = max(entry["delta_max_abs"], mx)
        if mx > 0.0:
            entry["tensor_updated"] += 1

    summary: Dict[str, Dict[str, Any]] = {}
    for subsys, entry in sorted(by_subsys.items()):
        summary[subsys] = {
            "tensor_total": entry["tensor_total"],
            "tensor_updated": entry["tensor_updated"],
            "delta_l2_norm": math.sqrt(entry["delta_sq_sum"]),
            "delta_max_abs": entry["delta_max_abs"],
        }
    return summary


def summarize_proposal_target_sampling(roi_head: nn.Module) -> Dict[str, Any]:
    """Export ProposalTargetLayer sampled_inds parent/duplicate/cross-GT diagnostics."""
    layers = getattr(roi_head, "proposal_target_layers", [])
    rot_num = int(getattr(roi_head, "rot_num", 3))
    records = []
    for idx in range(min(rot_num, len(layers))):
        rec = getattr(layers[idx], "last_sampling_record", None)
        records.append(rec)

    out: Dict[str, Any] = {"stages": {}}
    for stage_idx, rec in enumerate(records):
        if rec is None:
            continue
        inds = rec["sampled_inds"]  # [B, R]
        gts = rec["gt_assignment"]  # [B, R]
        B, R = inds.shape
        row_arange = torch.arange(R, dtype=inds.dtype).unsqueeze(0).expand(B, R)
        row_mismatch_rate = float((inds != row_arange).float().mean().item())
        dup_rates = []
        for b in range(B):
            unique_cnt = int(torch.unique(inds[b]).numel())
            dup_rates.append(1.0 - (unique_cnt / float(max(R, 1))))
        stage_info: Dict[str, Any] = {
            "roi_per_image": int(R),
            "parent_row_mismatch_rate": row_mismatch_rate,
            "duplicate_rate": sum(dup_rates) / max(len(dup_rates), 1),
        }
        if stage_idx >= 1 and records[stage_idx - 1] is not None:
            prev_gts = records[stage_idx - 1]["gt_assignment"]  # [B, R]
            # Row-wise historical comparison (without gathering by sampled_inds):
            cross_gt_unaligned = float((gts != prev_gts).float().mean().item())
            # Parent-gathered comparison (if inds are within [0, R)):
            valid_parent = (inds >= 0) & (inds < prev_gts.shape[1])
            safe_inds = inds.clamp(0, prev_gts.shape[1] - 1)
            gathered_prev_gt = torch.gather(prev_gts, dim=1, index=safe_inds)
            if bool(valid_parent.any()):
                cross_gt_parent = float((gts[valid_parent] != gathered_prev_gt[valid_parent]).float().mean().item())
            else:
                cross_gt_parent = 0.0
            stage_info["cross_gt_rate_vs_same_row"] = cross_gt_unaligned
            stage_info["cross_gt_rate_vs_parent_idx"] = cross_gt_parent
        out["stages"][f"stage_{stage_idx}"] = stage_info
    return out
