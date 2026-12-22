"""FlexGlue CrossBlock and DFormerv2 GeoPriorGen adaptations for VirConv-T RoI grids.

Round-1 scope: A1 and A2p ONLY (last refinement stage V-queries-R unidirectional residual).

================================================================================
DONOR SOURCE PROVENANCE & LICENSE NOTICES
================================================================================

1. FlexGlue (MIT License)
   - Upstream repository: https://github.com/cvg/FlexGlue
   - Copyright (c) 2026 Computer Vision and Geometry Lab
   - Local archive file: E:\\litianhong\\code_txt\\Virconv改造模块\\flexglue-8a5edab282632443.txt
     SHA256: E2A9C081BD1717E3862455F0D93EF5E8FF0866BCEB6036278A69B71DF4BFE81E
     (Note: '8a5edab282632443' is the text bundle filename suffix, NOT a verified git commit.)
   - Extracted original file & line ranges in text archive:
     * LICENSE: lines 503-526 (MIT License)
     * flexglue/utils/modules.py:
       - attention(): lines 1723-1731
       - ffn(): lines 1743-1749
       - CrossBlock: lines 1806-1829

2. DFormerv2 (MIT License)
   - Upstream repository: https://github.com/VCIP-RGBD/DFormer
   - Copyright (c) 2023 VCIP-RGBD (Author: yinbow, bowenyin@mail.nankai.edu.cn)
   - Local archive file: E:\\litianhong\\code_txt\\Virconv改造模块\\dformer-8a5edab282632443.txt
     SHA256: 3AC2DEC68ACE17FA3992AA800FD6B59B3837D3A98F1F94255FC5CF87E7EBE3AA
     (Note: '8a5edab282632443' is the text bundle filename suffix, NOT a verified git commit.)
   - Extracted original file & line ranges in text archive:
     * LICENSE: lines 1581-1604 (MIT License)
     * models/encoders/DFormerv2.py:
       - GeoPriorGen: lines 62460-62557 (per-head decay log(1 - 2^(-init - range*h/H)), L1 distance, learnable weight)
       - Full_GSA: lines 62624-62678 (scaled QK^T + geo_prior bias -> softmax -> V matmul order)

MIT License Permission Notice (applies to both FlexGlue and DFormerv2 donor code):
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
================================================================================
"""

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


DONOR_PROVENANCE: Dict[str, Any] = {
    "flexglue": {
        "repository": "https://github.com/cvg/FlexGlue",
        "license": "MIT",
        "copyright": "Copyright (c) 2026 Computer Vision and Geometry Lab",
        "archive_file": "flexglue-8a5edab282632443.txt",
        "archive_sha256": "E2A9C081BD1717E3862455F0D93EF5E8FF0866BCEB6036278A69B71DF4BFE81E",
        "filename_suffix_is_commit": False,
        "source_path": "flexglue/utils/modules.py",
        "line_ranges": {
            "LICENSE": "503-526",
            "attention": "1723-1731",
            "ffn": "1743-1749",
            "CrossBlock": "1806-1829",
        },
    },
    "dformerv2": {
        "repository": "https://github.com/VCIP-RGBD/DFormer",
        "license": "MIT",
        "copyright": "Copyright (c) 2023 VCIP-RGBD",
        "archive_file": "dformer-8a5edab282632443.txt",
        "archive_sha256": "3AC2DEC68ACE17FA3992AA800FD6B59B3837D3A98F1F94255FC5CF87E7EBE3AA",
        "filename_suffix_is_commit": False,
        "source_path": "models/encoders/DFormerv2.py",
        "line_ranges": {
            "LICENSE": "1581-1604",
            "GeoPriorGen": "62460-62557",
            "Full_GSA": "62624-62678",
        },
    },
}


# ---------------------------------------------------------------------------
# Verbatim FlexGlue donor components (flexglue/utils/modules.py L1723-1829)
# ---------------------------------------------------------------------------

def donor_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Verbatim FlexGlue attention on token-major (B, N, H, D) tensors -> (B, N, H * D)."""
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    )
    return out.transpose(1, 2).flatten(-2)


def ffn(dim: int) -> nn.Sequential:
    """Verbatim FlexGlue FFN (flexglue/utils/modules.py L1743-1749)."""
    return nn.Sequential(
        nn.Linear(2 * dim, 2 * dim),
        nn.LayerNorm(2 * dim),
        nn.GELU(),
        nn.Linear(2 * dim, dim),
    )


class DonorCrossBlock(nn.Module):
    """Verbatim FlexGlue CrossBlock (flexglue/utils/modules.py L1806-1829).

    Retained as the ground-truth reference to verify exact value-by-value output
    and gradient equivalence against CrossBlock on all-valid unmasked inputs.
    """

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.to_qk = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.Linear(dim, dim)
        self.qk_norm = nn.LayerNorm(dim // num_heads)
        self.message_norm = nn.LayerNorm(dim)
        self.ffn = ffn(dim)

    def forward(
        self, x0: torch.Tensor, x1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        qk0, qk1, v0, v1 = (  # token-major (B, N, H, D)
            t.unflatten(-1, (self.num_heads, -1))
            for t in (self.to_qk(x0), self.to_qk(x1), self.to_v(x0), self.to_v(x1))
        )
        qk0, qk1 = self.qk_norm(qk0).to(v0.dtype), self.qk_norm(qk1).to(v1.dtype)
        m0 = self.to_out(donor_attention(qk0, qk1, v1))
        m1 = self.to_out(donor_attention(qk1, qk0, v0))
        x0 = x0 + self.ffn(torch.cat([x0, self.message_norm(m0)], -1))
        x1 = x1 + self.ffn(torch.cat([x1, self.message_norm(m1)], -1))
        return x0, x1


# ---------------------------------------------------------------------------
# Masked & Geo-Biased FlexGlue CrossBlock + DFormerv2 RectGeoPriorGen
# ---------------------------------------------------------------------------

def masked_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_bias: Optional[torch.Tensor] = None,
    key_valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """PyTorch attention matching FlexGlue SDPA + DFormerv2 Full_GSA bias order.

    Order of operations (Full_GSA L62663-62666 & Round-1 spec L60-62):
      1. logits = (Q @ K^T) / sqrt(D)     (for D=16, sqrt(D)=4 -> QK^T / 4)
      2. logits = logits + B              (when A2p spatial bias B is provided)
      3. mask invalid keys with -inf      (requires >=1 valid key per active RoI)
      4. attn = softmax(logits, dim=-1)
      5. out = (attn @ V).transpose(1, 2).flatten(-2)
    """
    q_h = q.transpose(1, 2)  # (B, H, N_q, D)
    k_h = k.transpose(1, 2)  # (B, H, N_k, D)
    v_h = v.transpose(1, 2)  # (B, H, N_k, D)
    scale = q_h.shape[-1] ** -0.5

    logits = torch.matmul(q_h, k_h.transpose(-2, -1)) * scale
    if attn_bias is not None:
        logits = logits + attn_bias.to(dtype=logits.dtype)
    if key_valid_mask is not None:
        if not bool(key_valid_mask.any(dim=-1).all()):
            raise ValueError("masked_attention expects empty-key RoIs to be filtered before softmax")
        logits = logits.masked_fill(~key_valid_mask[:, None, None, :], float("-inf"))

    attn = torch.softmax(logits, dim=-1)
    out = torch.matmul(attn, v_h).transpose(1, 2).flatten(-2)
    return out, attn


class CrossBlock(nn.Module):
    """FlexGlue CrossBlock with key-validity masking, optional additive bias, and unidirectional query.

    Preserves the exact parameter names, shapes, shared to_qk / to_v / to_out,
    per-head qk_norm, message_norm, and ffn of FlexGlue CrossBlock.
    """

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.to_qk = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.Linear(dim, dim)
        self.qk_norm = nn.LayerNorm(dim // num_heads)
        self.message_norm = nn.LayerNorm(dim)
        self.ffn = ffn(dim)

    def forward_query(
        self,
        x_query: torch.Tensor,
        x_key: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
        key_valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute only the effective query->key direction (V queries R in A1/A2p)."""
        qk_q, qk_k, v_k = (
            t.unflatten(-1, (self.num_heads, -1))
            for t in (self.to_qk(x_query), self.to_qk(x_key), self.to_v(x_key))
        )
        qk_q = self.qk_norm(qk_q).to(v_k.dtype)
        qk_k = self.qk_norm(qk_k).to(v_k.dtype)
        attn_out, attn_weights = masked_attention(
            qk_q,
            qk_k,
            v_k,
            attn_bias=attn_bias,
            key_valid_mask=key_valid_mask,
        )
        m_q = self.to_out(attn_out)
        x_out = x_query + self.ffn(torch.cat([x_query, self.message_norm(m_q)], dim=-1))
        return x_out, attn_weights


def normalized_roi_grid_centers(grid_size: int) -> torch.Tensor:
    """Normalized RoI local grid centers in [-0.5, 0.5]^3 matching TEDMHead.get_dense_grid_points.

    In TEDMHead.get_dense_grid_points (pcdet/models/roi_heads/ted_head.py L681-689):
        dense_idx = ones((G, G, G)).nonzero().float()   # [G^3, 3] in [x_idx, y_idx, z_idx] order
        local_pts = ((dense_idx + 0.5) / G - 0.5) * local_roi_size
    Dividing out local_roi_size yields u = (dense_idx + 0.5) / G - 0.5 in [-0.5, 0.5]^3.
    """
    if grid_size <= 0:
        raise ValueError(f"grid_size must be positive, got {grid_size}")
    faked = torch.ones((grid_size, grid_size, grid_size), dtype=torch.float32)
    dense_idx = faked.nonzero(as_tuple=False).float()
    return (dense_idx + 0.5) / float(grid_size) - 0.5


class RectGeoPriorGen(nn.Module):
    """Rectangular 3D RoI-grid spatial decay bias adapted from DFormerv2 GeoPriorGen.

    Adapted from models/encoders/DFormerv2.py L62460-62496 & L62550-62553:
      - h = 0 .. H-1, decay_h = log(1 - 2^(-initial_value - heads_range * h / H))
      - Dpos = pos_scale * L1(u_V - u_R), u_V in [-0.5, 0.5]^3 (64x3), u_R in [-0.5, 0.5]^3 (216x3)
      - Cached base buffer: pos_decay_base = decay_h * Dpos of shape [1, 4, 64, 216]
      - Forward bias: B_h = w_pos * pos_decay_base (transposed only if reverse=True)

    NOTE:
      1. Pure leaf nn.Module (zero child Modules) so OpenPCDet's leaf-based flatten_model
         in tools/train_utils/optimization/__init__.py collects self.w_pos into OptimWrapper.
      2. Regular grid-center L1 distance represents RoI-normalized spatial proximity ONLY;
         it is NOT depth confidence or observed depth discrepancy.
    """

    def __init__(
        self,
        num_heads: int = 4,
        grid_size_q: int = 4,
        grid_size_k: int = 6,
        initial_value: float = 2.0,
        heads_range: float = 4.0,
        w_pos_init: float = 1.0,
        pos_scale: float = 4.0,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.grid_size_q = int(grid_size_q)
        self.grid_size_k = int(grid_size_k)
        self.initial_value = float(initial_value)
        self.heads_range = float(heads_range)
        self.pos_scale = float(pos_scale)

        self.w_pos = nn.Parameter(
            torch.full((1, 1, 1, 1), float(w_pos_init), dtype=torch.float32),
            requires_grad=True,
        )

        head_idx = torch.arange(self.num_heads, dtype=torch.float32)
        decay = torch.log(
            1.0 - 2.0 ** (-self.initial_value - self.heads_range * head_idx / float(self.num_heads))
        )

        u_q = normalized_roi_grid_centers(self.grid_size_q)  # [64, 3]
        u_k = normalized_roi_grid_centers(self.grid_size_k)  # [216, 3]
        d_pos = self.pos_scale * (u_q[:, None, :] - u_k[None, :, :]).abs().sum(dim=-1)  # [64, 216]
        pos_decay_base = decay[None, :, None, None] * d_pos[None, None, :, :]  # [1, 4, 64, 216]

        self.register_buffer("decay", decay)
        self.register_buffer("u_q", u_q)
        self.register_buffer("u_k", u_k)
        self.register_buffer("d_pos", d_pos[None, None, :, :])
        self.register_buffer("pos_decay_base", pos_decay_base)

    def forward(self, reverse: bool = False) -> torch.Tensor:
        bias = self.w_pos * self.pos_decay_base  # [1, 4, 64, 216]
        if reverse:
            return bias.transpose(-2, -1)
        return bias


class RoIGridGraft(nn.Module):
    """Round-1 RoI cross-modal grid exchange module for VirConv-T (A1 and A2p).

    - Input:
        R: [M, 216, 128] real stream RoI grid features, valid_r: [M, 216] bool
        V: [M, 64, 128] virtual (MM) stream RoI grid features, valid_v: [M, 64] bool
    - Computation:
        r = Linear_r(128 -> 64)(R)
        v = Linear_v(128 -> 64)(V)
        v_out = CrossBlock(dim=64, heads=4).forward_query(v, r, attn_bias=B_A2p, key_valid_mask=valid_r)
        delta_V = W_out(64 -> 128)(v_out - v)   # W_out weight & bias zero-initialized, no extra gate
        Zero delta_V on invalid queries (~valid_v) AFTER W_out; skip RoIs with all-empty keys (~valid_r.any).
        V_new = V + delta_V
        R_new = R (unchanged)
    """

    SUPPORTED_VARIANTS = ("A1", "A2p")

    def __init__(
        self,
        variant: str = "A1",
        in_dim_r: int = 128,
        in_dim_v: int = 128,
        hidden_dim: int = 64,
        num_heads: int = 4,
        grid_size_r: int = 6,
        grid_size_v: int = 4,
        chunk_size: Optional[int] = 32,
        strict_mm_source: bool = True,
        geo_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        if variant not in self.SUPPORTED_VARIANTS:
            raise ValueError(f"Round-1 RoIGridGraft only supports {self.SUPPORTED_VARIANTS}, got {variant!r}")
        if in_dim_r != 128 or in_dim_v != 128:
            raise ValueError(f"Expected 128-channel R and V pooled grids, got R={in_dim_r}, V={in_dim_v}")
        if grid_size_r != 6 or grid_size_v != 4:
            raise ValueError(f"Expected grid sizes R=6 (216) and V=4 (64), got R={grid_size_r}, V={grid_size_v}")

        self.variant = variant
        self.in_dim_r = int(in_dim_r)
        self.in_dim_v = int(in_dim_v)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_tokens_r = int(grid_size_r ** 3)  # 216
        self.num_tokens_v = int(grid_size_v ** 3)  # 64
        self.chunk_size = None if (chunk_size is None or int(chunk_size) <= 0) else int(chunk_size)
        self.strict_mm_source = bool(strict_mm_source)

        # Initialize shared A1 layers first so A1 and A2p receive identical initial weights under INIT_SEED.
        self.r_proj = nn.Linear(self.in_dim_r, self.hidden_dim, bias=True)
        self.v_proj = nn.Linear(self.in_dim_v, self.hidden_dim, bias=True)
        self.cross_block = CrossBlock(dim=self.hidden_dim, num_heads=self.num_heads)
        self.w_out = nn.Linear(self.hidden_dim, self.in_dim_v, bias=True)
        nn.init.zeros_(self.w_out.weight)
        nn.init.zeros_(self.w_out.bias)

        self.geo_prior: Optional[RectGeoPriorGen] = None
        if self.variant == "A2p":
            gcfg = geo_cfg or {}
            self.geo_prior = RectGeoPriorGen(
                num_heads=self.num_heads,
                grid_size_q=grid_size_v,
                grid_size_k=grid_size_r,
                initial_value=float(gcfg.get("INITIAL_VALUE", 2.0)),
                heads_range=float(gcfg.get("HEADS_RANGE", 4.0)),
                w_pos_init=float(gcfg.get("W_POS_INIT", 1.0)),
                pos_scale=float(gcfg.get("POS_SCALE", 4.0)),
            )

        self.last_stats: Dict[str, float] = {}

    def forward(
        self,
        R: torch.Tensor,
        V: torch.Tensor,
        valid_r: torch.Tensor,
        valid_v: torch.Tensor,
        chunk_size: Optional[int] = -1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if R.ndim != 3 or R.shape[1:] != (self.num_tokens_r, self.in_dim_r):
            raise AssertionError(
                f"Expected R shape [M, {self.num_tokens_r}, {self.in_dim_r}], got {tuple(R.shape)}"
            )
        if V.ndim != 3 or V.shape[0] != R.shape[0] or V.shape[1:] != (self.num_tokens_v, self.in_dim_v):
            raise AssertionError(
                f"Expected V shape [{R.shape[0]}, {self.num_tokens_v}, {self.in_dim_v}], got {tuple(V.shape)}"
            )
        M = R.shape[0]
        if valid_r.shape != (M, self.num_tokens_r) or valid_r.dtype != torch.bool:
            raise AssertionError(
                f"Expected bool valid_r of shape [{M}, {self.num_tokens_r}], got {tuple(valid_r.shape)} ({valid_r.dtype})"
            )
        if valid_v.shape != (M, self.num_tokens_v) or valid_v.dtype != torch.bool:
            raise AssertionError(
                f"Expected bool valid_v of shape [{M}, {self.num_tokens_v}], got {tuple(valid_v.shape)} ({valid_v.dtype})"
            )

        eff_chunk = self.chunk_size if chunk_size == -1 else (
            None if (chunk_size is None or int(chunk_size) <= 0) else int(chunk_size)
        )

        has_valid_r = valid_r.any(dim=-1)
        has_valid_v = valid_v.any(dim=-1)
        active_roi_mask = has_valid_r & has_valid_v
        active_indices = torch.nonzero(active_roi_mask, as_tuple=False).squeeze(-1)

        if active_indices.numel() == 0:
            self._record_stats(
                R=R,
                V=V,
                delta_full=None,
                valid_r=valid_r,
                valid_v=valid_v,
                has_valid_r=has_valid_r,
                active_roi_mask=active_roi_mask,
                entropy_sum=0.0,
                entropy_norm_sum=0.0,
                entropy_count=0,
                entropy_norm_count=0,
            )
            return R, V

        attn_bias = self.geo_prior(reverse=False) if self.geo_prior is not None else None
        index_chunks = (
            [active_indices]
            if eff_chunk is None or active_indices.numel() <= eff_chunk
            else list(active_indices.split(eff_chunk, dim=0))
        )

        delta_chunks = []
        entropy_sum = 0.0
        entropy_count = 0
        entropy_norm_sum = 0.0
        entropy_norm_count = 0

        for idx_c in index_chunks:
            r_in = R.index_select(0, idx_c)
            v_in = V.index_select(0, idx_c)
            vr_c = valid_r.index_select(0, idx_c)
            vv_c = valid_v.index_select(0, idx_c)

            r_lat = self.r_proj(r_in)
            v_lat = self.v_proj(v_in)
            v_out, attn_w = self.cross_block.forward_query(
                v_lat,
                r_lat,
                attn_bias=attn_bias,
                key_valid_mask=vr_c,
            )
            delta_c = self.w_out(v_out - v_lat)
            # Zero invalid virtual queries AFTER W_out so W_out.bias cannot leak into invalid tokens.
            delta_c = torch.where(vv_c.unsqueeze(-1), delta_c, torch.zeros_like(delta_c))
            delta_chunks.append(delta_c)

            with torch.no_grad():
                # attn_w: [C, H, 64, 216]
                ent = -(attn_w * attn_w.clamp_min(1e-12).log()).sum(dim=-1)  # [C, H, 64]
                vv_expand = vv_c[:, None, :].expand_as(ent)
                valid_ent = ent[vv_expand]
                if valid_ent.numel() > 0:
                    entropy_sum += float(valid_ent.sum().item())
                    entropy_count += int(valid_ent.numel())
                    key_cnt = vr_c.sum(dim=-1)  # [C]
                    multi_key = key_cnt >= 2
                    if bool(multi_key.any()):
                        denom = key_cnt[multi_key].float().log()[:, None, None]
                        ent_mk = ent[multi_key] / denom
                        vv_mk = vv_expand[multi_key]
                        valid_ent_norm = ent_mk[vv_mk]
                        if valid_ent_norm.numel() > 0:
                            entropy_norm_sum += float(valid_ent_norm.sum().item())
                            entropy_norm_count += int(valid_ent_norm.numel())

        delta_active = torch.cat(delta_chunks, dim=0)
        delta_full = V.new_zeros(V.shape).index_copy(0, active_indices, delta_active)
        V_new = V + delta_full

        self._record_stats(
            R=R,
            V=V,
            delta_full=delta_full,
            valid_r=valid_r,
            valid_v=valid_v,
            has_valid_r=has_valid_r,
            active_roi_mask=active_roi_mask,
            entropy_sum=entropy_sum,
            entropy_norm_sum=entropy_norm_sum,
            entropy_count=entropy_count,
            entropy_norm_count=entropy_norm_count,
        )
        return R, V_new

    @torch.no_grad()
    def _record_stats(
        self,
        R: torch.Tensor,
        V: torch.Tensor,
        delta_full: Optional[torch.Tensor],
        valid_r: torch.Tensor,
        valid_v: torch.Tensor,
        has_valid_r: torch.Tensor,
        active_roi_mask: torch.Tensor,
        entropy_sum: float,
        entropy_norm_sum: float,
        entropy_count: int,
        entropy_norm_count: int,
    ) -> None:
        M = R.shape[0]
        if delta_full is None or M == 0:
            res_ratio_frob = 0.0
            res_ratio_token = 0.0
        else:
            v_frob = float(V.norm().item())
            d_frob = float(delta_full.norm().item())
            res_ratio_frob = 0.0 if v_frob == 0.0 else (d_frob / max(v_frob, 1e-8))
            active_valid_q = valid_v & active_roi_mask[:, None]
            if bool(active_valid_q.any()):
                d_tok = delta_full[active_valid_q].norm(dim=-1)
                v_tok = V[active_valid_q].norm(dim=-1).clamp_min(1e-8)
                res_ratio_token = float((d_tok / v_tok).mean().item())
            else:
                res_ratio_token = 0.0

        stats: Dict[str, float] = {
            "roi_count": float(M),
            "valid_r_token_rate": float(valid_r.float().mean().item()) if M > 0 else 0.0,
            "valid_v_token_rate": float(valid_v.float().mean().item()) if M > 0 else 0.0,
            "active_roi_rate": float(active_roi_mask.float().mean().item()) if M > 0 else 0.0,
            "empty_key_roi_rate": float((~has_valid_r).float().mean().item()) if M > 0 else 0.0,
            "residual_norm_ratio": res_ratio_frob,
            "residual_token_norm_ratio": res_ratio_token,
            "attn_entropy": (entropy_sum / entropy_count) if entropy_count > 0 else 0.0,
            "attn_entropy_norm": (entropy_norm_sum / entropy_norm_count) if entropy_norm_count > 0 else 0.0,
            "w_out_weight_norm": float(self.w_out.weight.norm().item()),
            "w_out_bias_norm": float(self.w_out.bias.norm().item()),
        }
        if self.geo_prior is not None:
            stats["w_pos"] = float(self.geo_prior.w_pos.item())
        self.last_stats = stats


def build_roi_graft(
    graft_cfg: Dict[str, Any],
    grid_size_r: int = 6,
    grid_size_v: int = 4,
    in_dim_r: int = 128,
    in_dim_v: int = 128,
) -> RoIGridGraft:
    """Build A1 or A2p RoIGridGraft from MODEL.ROI_HEAD.ROI_GRAFT config."""
    variant = str(graft_cfg.get("VARIANT", "A1"))
    in_dim = int(graft_cfg.get("IN_DIM", 128))
    if in_dim != in_dim_r or in_dim != in_dim_v:
        raise ValueError(
            f"Config IN_DIM={in_dim} mismatches pooled channels (R={in_dim_r}, V={in_dim_v})"
        )
    return RoIGridGraft(
        variant=variant,
        in_dim_r=in_dim_r,
        in_dim_v=in_dim_v,
        hidden_dim=int(graft_cfg.get("HIDDEN_DIM", 64)),
        num_heads=int(graft_cfg.get("NUM_HEADS", 4)),
        grid_size_r=grid_size_r,
        grid_size_v=grid_size_v,
        chunk_size=graft_cfg.get("CHUNK_SIZE", 32),
        strict_mm_source=bool(graft_cfg.get("STRICT_MM_SOURCE", True)),
        geo_cfg=graft_cfg.get("GEO_PRIOR", None),
    )
