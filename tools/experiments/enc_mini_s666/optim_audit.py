"""Optimizer builder, 60+5 schedules, and full parameter/gradient/update audits for `enc_mini_s666`.

Key guarantees (§2.2, §2.3, and User Requirement 4 & 8):
1. Preserves native `OptimWrapper` (`Adam` with `betas=(0.9, 0.99)`, `true_wd=True`, `bn_wd=True`,
   `OneCycle` `LR=0.01`, `DIV_FACTOR=10`, `PCT_START=0.4`, `MOMS=[0.95, 0.85]`, `WD=0.01`) for all
   base VirConv-T convolutional & head layers AND LSK3DNet `SparseBasicBlock` layers.
2. Assigns discriminative parameter groups when Transformer / attention blocks (`LitePTStageAdapter`,
   or future `NeuralMemory` / `LitePT` blocks in E4/E5) are present:
   - `base_conv_and_heads`: `lr_mult = 1.0`, `wd = 0.01`
   - `attn_decay`: `lr_mult = ATTN_LR_MULT` (default `0.1`, matching official LitePT `10:1` ratio), `wd = 0.01`
   - `attn_no_decay` (`LayerNorm` weights/biases & 1D biases inside attention adapters):
     `lr_mult = ATTN_LR_MULT`, `wd = ATTN_NORM_BIAS_WD` (default `0.0`).
3. Supports seamless 5-epoch tail finetuning (Epochs 61-65) inheriting Epoch-60 model weights AND
   Adam first/second moments (`exp_avg`, `exp_avg_sq`), stepping a dedicated cosine LR schedule
   from `0.0002` down to `0.000002` (`TAIL_ATTN_LR_MULT = 0.5`).
4. Audits by Python object `id(param)` that 100% of trainable parameters (except the 4 historical
   non-leaf `TEDMHead` MHA `in_proj_*` tensors inherited from upstream OpenPCDet `flatten_model`)
   are registered in `optimizer.opt.param_groups` without missing or duplicate parameters, that no
   module or BatchNorm is frozen, and reports per-subsystem gradient L2 norms and parameter updates.
"""

from collections import OrderedDict
from functools import partial
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from tools.train_utils.optimization import build_optimizer as build_native_optimizer
from tools.train_utils.optimization.fastai_optim import OptimWrapper, bn_types

LEGACY_TED_MHA_DIRECT_PARAMS = frozenset(
    {
        "roi_head.cross_attention_layers.0.att.in_proj_weight",
        "roi_head.cross_attention_layers.0.att.in_proj_bias",
        "roi_head.cross_attention_layers_mm.0.att.in_proj_weight",
        "roi_head.cross_attention_layers_mm.0.att.in_proj_bias",
    }
)


def is_attention_adapter_param(name: str) -> bool:
    """Identify Transformer/attention/global-memory parameters requiring Transformer LR/WD rules."""
    tokens = (
        ".s3_litept.",
        ".s4_litept.",
        ".s5_litept.",
        ".litept",
        ".neural_memory.",
        ".convneur",
    )
    return any(tok in name for tok in tokens)


def is_no_weight_decay_attn_param(name: str, param: nn.Parameter) -> bool:
    """Standard Transformer no-weight-decay rule for LayerNorm / Norm and 1D biases."""
    lower = name.lower()
    if param.ndim <= 1 or name.endswith(".bias"):
        return True
    if any(k in lower for k in (".norm", "layernorm", "rms_norm")):
        return True
    return False


def classify_enc_subsystem(name: str) -> str:
    """Granular subsystem classification for gradient & weight-update reporting."""
    if name.startswith("vfe."):
        return "vfe"
    if name.startswith("backbone_3d.vir_conv"):
        return "backbone_3d_mm_nrconv"
    if name.startswith("backbone_3d.conv_input") or name.startswith("backbone_3d.conv1"):
        return "backbone_3d_stem_s1"
    if name.startswith("backbone_3d.s2_down"):
        return "backbone_3d_s2_down"
    if name.startswith("backbone_3d.s2_block") or name.startswith("backbone_3d.conv2"):
        return "backbone_3d_s2_enc"
    if name.startswith("backbone_3d.s3_down"):
        return "backbone_3d_s3_down"
    if name.startswith("backbone_3d.s3_block") or name.startswith("backbone_3d.conv3"):
        return "backbone_3d_s3_lsk_or_conv"
    if name.startswith("backbone_3d.s3_litept"):
        return "backbone_3d_s3_litept"
    if name.startswith("backbone_3d.s4_down"):
        return "backbone_3d_s4_down"
    if name.startswith("backbone_3d.s4_litept"):
        return "backbone_3d_s4_litept"
    if name.startswith("backbone_3d.s4_fallback_conv") or name.startswith("backbone_3d.conv4"):
        return "backbone_3d_s4_conv"
    if name.startswith("backbone_3d.sed") or name.startswith("backbone_3d.s5"):
        return "backbone_3d_sed_multiscale"
    if name.startswith("backbone_3d.conv_out"):
        return "backbone_3d_conv_out"
    if name.startswith("backbone_3d."):
        return "backbone_3d_other"
    if name.startswith("map_to_bev_module."):
        return "map_to_bev"
    if name.startswith("backbone_2d."):
        return "backbone_2d_bev"
    if name.startswith("dense_head."):
        return "dense_head_rpn"
    if name.startswith("roi_head."):
        return "roi_head_tedm"
    return "other"


class _ParamBucketModule(nn.Module):
    """Leaf parameter holder so `OptimWrapper.create` binds an exact list of Parameter tensors."""

    def __init__(self, params: Sequence[nn.Parameter]):
        super().__init__()
        for idx, p in enumerate(params):
            self.register_parameter(f"p_{idx}", p)


def build_enc_optimizer(model: nn.Module, optim_cfg) -> Tuple[OptimWrapper, Dict[str, Any]]:
    """Build `OptimWrapper` preserving exact base VirConv leaf behavior + discriminative attn groups."""
    has_attn = any(is_attention_adapter_param(n) for n, p in model.named_parameters() if p.requires_grad)
    base_wd = float(optim_cfg.WEIGHT_DECAY)
    attn_lr_mult = float(optim_cfg.get("ATTN_LR_MULT", 0.1))
    attn_norm_wd = float(optim_cfg.get("ATTN_NORM_BIAS_WD", 0.0))

    if not has_attn:
        optimizer = build_native_optimizer(model, optim_cfg)
        meta = {
            "mode": "native_single_group",
            "group_names": ["base_conv_and_heads"],
            "lr_multipliers": [1.0],
            "weight_decays": [base_wd],
        }
        return optimizer, meta

    # Collect leaf modules exactly like upstream `flatten_model` for non-attention modules,
    # while routing attention adapter parameters into `attn_decay` and `attn_no_decay`.
    param_to_name = {id(p): n for n, p in model.named_parameters()}

    def _flatten_leaves(m: nn.Module) -> List[nn.Module]:
        ch = list(m.children())
        return sum(map(_flatten_leaves, ch), []) if len(ch) > 0 else [m]

    base_non_bn_params: List[nn.Parameter] = []
    base_bn_params: List[nn.Parameter] = []
    seen_ids: Set[int] = set()

    for leaf in _flatten_leaves(model):
        is_bn = isinstance(leaf, bn_types)
        for p in leaf.parameters():
            if not p.requires_grad or id(p) in seen_ids:
                continue
            pname = param_to_name.get(id(p), "")
            if is_attention_adapter_param(pname):
                continue
            seen_ids.add(id(p))
            if is_bn:
                base_bn_params.append(p)
            else:
                base_non_bn_params.append(p)

    # Also catch any direct parameter in `backbone_3d` not inLEGACY_TED_MHA_DIRECT_PARAMS
    attn_decay_params: List[nn.Parameter] = []
    attn_no_decay_params: List[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        if name in LEGACY_TED_MHA_DIRECT_PARAMS:
            continue
        seen_ids.add(id(p))
        if is_attention_adapter_param(name):
            if is_no_weight_decay_attn_param(name, p):
                attn_no_decay_params.append(p)
            else:
                attn_decay_params.append(p)
        else:
            base_non_bn_params.append(p)

    # Construct layer_groups for OptimWrapper:
    # Group 0: base conv & detector heads (contains non-BN bucket + BN wrapper if needed)
    base_children: List[nn.Module] = [_ParamBucketModule(base_non_bn_params)]
    if base_bn_params:
        # Subclass BatchNorm1d container? Simpler: OptimWrapper splits `l.children()` by `isinstance(c, bn_types)`.
        # Since `bn_wd=True` in VirConv applies the exact same `1 - wd * lr` to both pg1 and pg2,
        # keeping non-BN and BN in `base_conv_and_heads` preserves 100% identical Adam + decoupled WD math!
        base_children.append(_ParamBucketModule(base_bn_params))

    layer_groups: List[nn.Module] = [nn.Sequential(*base_children)]
    group_names = ["base_conv_and_heads"]
    lr_mults = [1.0]
    wds = [base_wd]

    if attn_decay_params:
        layer_groups.append(nn.Sequential(_ParamBucketModule(attn_decay_params)))
        group_names.append("attn_decay")
        lr_mults.append(attn_lr_mult)
        wds.append(base_wd)

    if attn_no_decay_params:
        layer_groups.append(nn.Sequential(_ParamBucketModule(attn_no_decay_params)))
        group_names.append("attn_no_decay")
        lr_mults.append(attn_lr_mult)
        wds.append(attn_norm_wd)

    opt_func = partial(optim.Adam, betas=(0.9, 0.99))
    init_lrs = [3e-3 * mult for mult in lr_mults]
    optimizer = OptimWrapper.create(
        opt_func,
        init_lrs,
        layer_groups,
        wd=wds,
        true_wd=True,
        bn_wd=True,
    )
    meta = {
        "mode": "discriminative_multi_group",
        "group_names": group_names,
        "lr_multipliers": lr_mults,
        "weight_decays": wds,
        "group_tensor_counts": {
            "base_non_bn": len(base_non_bn_params),
            "base_bn": len(base_bn_params),
            "attn_decay": len(attn_decay_params),
            "attn_no_decay": len(attn_no_decay_params),
        },
    }
    return optimizer, meta


def _annealing_cos(start: float, end: float, pct: float) -> float:
    pct = min(max(float(pct), 0.0), 1.0)
    cos_out = math.cos(math.pi * pct) + 1.0
    return end + (start - end) / 2.0 * cos_out


class MultiGroupOneCycleScheduler:
    """Exact VirConv OneCycle schedule supporting per-group LR multipliers."""

    def __init__(
        self,
        optimizer: OptimWrapper,
        total_steps: int,
        lr_max: float,
        moms: Sequence[float],
        div_factor: float,
        pct_start: float,
        lr_multipliers: Sequence[float] = (1.0,),
    ):
        self.optimizer = optimizer
        self.total_steps = max(int(total_steps), 1)
        self.lr_max = float(lr_max)
        self.moms = [float(moms[0]), float(moms[1])]
        self.div_factor = float(div_factor)
        self.pct_start = float(pct_start)
        self.lr_multipliers = [float(m) for m in lr_multipliers]
        self.up_steps = int(self.total_steps * self.pct_start)
        self.down_steps = max(self.total_steps - self.up_steps, 1)
        self.step(0)

    def _base_lr_and_mom(self, step: int) -> Tuple[float, float]:
        low_lr = self.lr_max / self.div_factor
        if step < self.up_steps and self.up_steps > 0:
            pct = step / float(self.up_steps)
            base_lr = _annealing_cos(low_lr, self.lr_max, pct)
            mom = _annealing_cos(self.moms[0], self.moms[1], pct)
        else:
            pct = (step - self.up_steps) / float(self.down_steps)
            base_lr = _annealing_cos(self.lr_max, low_lr / 1e4, pct)
            mom = _annealing_cos(self.moms[1], self.moms[0], pct)
        return base_lr, mom

    def step(self, step: int) -> None:
        base_lr, mom = self._base_lr_and_mom(int(step))
        if len(self.lr_multipliers) == 1:
            self.optimizer.lr = base_lr * self.lr_multipliers[0]
        else:
            self.optimizer.lr = [base_lr * m for m in self.lr_multipliers]
        self.optimizer.mom = mom

    def current_lrs(self) -> List[float]:
        raw_lrs = getattr(self.optimizer, "_lr", [float(self.optimizer.lr)])
        return [float(x) for x in raw_lrs]


class MultiGroupCosineTailScheduler:
    """5-epoch tail finetune cosine LR schedule (0.0002 -> 0.000002) inheriting Adam moments."""

    def __init__(
        self,
        optimizer: OptimWrapper,
        total_tail_steps: int,
        lr_start: float = 0.0002,
        lr_end: float = 0.000002,
        momentum_beta1: float = 0.85,
        lr_multipliers: Sequence[float] = (1.0,),
    ):
        self.optimizer = optimizer
        self.total_tail_steps = max(int(total_tail_steps), 1)
        self.lr_start = float(lr_start)
        self.lr_end = float(lr_end)
        self.momentum_beta1 = float(momentum_beta1)
        self.lr_multipliers = [float(m) for m in lr_multipliers]
        self.step(0)

    def step(self, tail_step: int) -> None:
        # `tail_step` is 0-indexed within the 5-epoch tail phase [0 .. total_tail_steps - 1]
        denom = max(self.total_tail_steps - 1, 1) if self.total_tail_steps > 1 else 1
        pct = min(max(float(tail_step) / float(denom), 0.0), 1.0)
        base_lr = _annealing_cos(self.lr_start, self.lr_end, pct)
        if len(self.lr_multipliers) == 1:
            self.optimizer.lr = base_lr * self.lr_multipliers[0]
        else:
            self.optimizer.lr = [base_lr * m for m in self.lr_multipliers]
        self.optimizer.mom = self.momentum_beta1

    def current_lrs(self) -> List[float]:
        raw_lrs = getattr(self.optimizer, "_lr", [float(self.optimizer.lr)])
        return [float(x) for x in raw_lrs]


def build_tail_lr_multipliers(optim_meta: Dict[str, Any], tail_cfg: Dict[str, Any]) -> List[float]:
    attn_mult = float(tail_cfg.get("ATTN_LR_MULT", 0.5))
    out = []
    for gname in optim_meta.get("group_names", ["base_conv_and_heads"]):
        if gname.startswith("attn_"):
            out.append(attn_mult)
        else:
            out.append(1.0)
    return out


def audit_optimizer_and_model(
    model: nn.Module,
    optimizer: OptimWrapper,
    require_train_mode: bool = True,
) -> Dict[str, Any]:
    """Verify full-detector trainability, BN state, and exact object-ID optimizer coverage."""
    if require_train_mode and not model.training:
        raise RuntimeError("Model must be in .train() mode for training coverage audit")

    parameterless_modules: List[str] = []
    for top_name in ("vfe", "backbone_3d", "map_to_bev_module", "backbone_2d", "dense_head", "roi_head"):
        sub = getattr(model, top_name, None)
        if sub is not None and len(list(sub.parameters())) == 0:
            parameterless_modules.append(f"{top_name} ({type(sub).__name__}: 0 params)")

    all_named: OrderedDict[str, nn.Parameter] = OrderedDict()
    id_to_name: Dict[int, str] = {}
    frozen_params: List[str] = []
    subsys_tensors: Dict[str, int] = {}
    subsys_numel: Dict[str, int] = {}

    for name, param in model.named_parameters():
        all_named[name] = param
        id_to_name[id(param)] = name
        if not param.requires_grad:
            frozen_params.append(name)
        sub = classify_enc_subsystem(name)
        subsys_tensors[sub] = subsys_tensors.get(sub, 0) + 1
        subsys_numel[sub] = subsys_numel.get(sub, 0) + int(param.numel())

    if frozen_params:
        raise RuntimeError(f"Forbidden frozen parameters found: {frozen_params}")

    bn_count = 0
    bn_eval: List[str] = []
    norm_count = 0
    for mname, mod in model.named_modules():
        if isinstance(mod, bn_types):
            bn_count += 1
            if require_train_mode and not mod.training:
                bn_eval.append(mname)
        elif isinstance(mod, nn.LayerNorm):
            norm_count += 1

    if bn_eval:
        raise RuntimeError(f"BatchNorm modules stuck in eval mode during training: {bn_eval}")

    raw_opt = getattr(optimizer, "opt", optimizer)
    seen_ids: Set[int] = set()
    duplicates: List[str] = []
    unknown_ids: List[int] = []
    pg_counts: List[int] = []

    for pg in raw_opt.param_groups:
        pg_counts.append(len(pg["params"]))
        for p in pg["params"]:
            pid = id(p)
            if pid in seen_ids:
                duplicates.append(id_to_name.get(pid, f"id_{pid}"))
            seen_ids.add(pid)
            if pid not in id_to_name:
                unknown_ids.append(pid)

    if duplicates:
        raise RuntimeError(f"Duplicate parameters in optimizer.param_groups: {duplicates}")
    if unknown_ids:
        raise RuntimeError(f"Optimizer contains {len(unknown_ids)} parameter(s) outside model")

    missing = [name for name, p in all_named.items() if id(p) not in seen_ids]
    missing_backbone = [n for n in missing if n.startswith("backbone_3d.")]
    if missing_backbone:
        raise RuntimeError(f"CRITICAL: backbone_3d parameters missing from optimizer: {missing_backbone}")

    unexpected_missing = [n for n in missing if n not in LEGACY_TED_MHA_DIRECT_PARAMS]
    if unexpected_missing:
        raise RuntimeError(f"Unexpected trainable parameters missing from optimizer: {unexpected_missing}")

    return {
        "total_named_parameters": len(all_named),
        "total_trainable_numel": sum(int(p.numel()) for p in all_named.values()),
        "optimizer_registered_tensors": len(seen_ids),
        "optimizer_raw_param_group_sizes": pg_counts,
        "frozen_parameters": frozen_params,
        "batchnorm_count": bn_count,
        "layernorm_count": norm_count,
        "all_bn_in_train_mode": len(bn_eval) == 0,
        "parameterless_modules": parameterless_modules,
        "legacy_ted_unflattened_mha_params": [n for n in missing if n in LEGACY_TED_MHA_DIRECT_PARAMS],
        "unexpected_missing_params": unexpected_missing,
        "duplicate_params": duplicates,
        "subsystem_tensor_counts": subsys_tensors,
        "subsystem_numel_counts": subsys_numel,
    }


@torch.no_grad()
def snapshot_trainable_params(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        name: p.detach().float().cpu().clone()
        for name, p in model.named_parameters()
        if p.requires_grad and name not in LEGACY_TED_MHA_DIRECT_PARAMS
    }


@torch.no_grad()
def collect_subsystem_gradients(model: nn.Module) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad or name in LEGACY_TED_MHA_DIRECT_PARAMS:
            continue
        sub = classify_enc_subsystem(name)
        rec = stats.setdefault(
            sub,
            {
                "tensor_total": 0,
                "tensor_with_grad": 0,
                "tensor_nonzero_grad": 0,
                "grad_sq_sum": 0.0,
                "grad_max_abs": 0.0,
                "all_finite": True,
            },
        )
        rec["tensor_total"] += 1
        if p.grad is not None:
            g = p.grad.detach().float()
            rec["tensor_with_grad"] += 1
            fin = bool(torch.isfinite(g).all().item())
            rec["all_finite"] = rec["all_finite"] and fin
            if fin and g.numel() > 0:
                rec["grad_sq_sum"] += float((g * g).sum().item())
                mx = float(g.abs().max().item())
                rec["grad_max_abs"] = max(rec["grad_max_abs"], mx)
                if mx > 0.0:
                    rec["tensor_nonzero_grad"] += 1

    out: Dict[str, Dict[str, Any]] = {}
    for sub, rec in sorted(stats.items()):
        out[sub] = {
            "tensor_total": rec["tensor_total"],
            "tensor_with_grad": rec["tensor_with_grad"],
            "tensor_nonzero_grad": rec["tensor_nonzero_grad"],
            "grad_l2_norm": math.sqrt(rec["grad_sq_sum"]),
            "grad_max_abs": rec["grad_max_abs"],
            "all_finite": rec["all_finite"],
        }
    return out


@torch.no_grad()
def collect_subsystem_updates(
    model: nn.Module, before: Dict[str, torch.Tensor]
) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad or name not in before:
            continue
        sub = classify_enc_subsystem(name)
        rec = stats.setdefault(
            sub,
            {
                "tensor_total": 0,
                "tensor_updated": 0,
                "delta_sq_sum": 0.0,
                "delta_max_abs": 0.0,
                "all_finite": True,
            },
        )
        rec["tensor_total"] += 1
        cur = p.detach().float().cpu()
        fin = bool(torch.isfinite(cur).all().item())
        rec["all_finite"] = rec["all_finite"] and fin
        diff = cur - before[name]
        if fin and diff.numel() > 0:
            sq = float((diff * diff).sum().item())
            mx = float(diff.abs().max().item())
            rec["delta_sq_sum"] += sq
            rec["delta_max_abs"] = max(rec["delta_max_abs"], mx)
            if mx > 0.0:
                rec["tensor_updated"] += 1

    out: Dict[str, Dict[str, Any]] = {}
    for sub, rec in sorted(stats.items()):
        out[sub] = {
            "tensor_total": rec["tensor_total"],
            "tensor_updated": rec["tensor_updated"],
            "delta_l2_norm": math.sqrt(rec["delta_sq_sum"]),
            "delta_max_abs": rec["delta_max_abs"],
            "all_finite": rec["all_finite"],
        }
    return out
