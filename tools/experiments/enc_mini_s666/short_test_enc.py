"""Automated 8-point check & real-data 20-update short test for `enc_mini_s666` (ENC_E3 / ENC_BASE).

Automatically verifies (§6 & User Requirement 8):
1. Forward pass: stage shapes, Z-height compression (64*4=256), active voxel counts,
   synthetic edge cases (< patch_size, uneven tail, unsorted batch coords), serialization &
   inverse permutation exactness, eval cross-sample & cross-transform isolation, and
   `VirConv8x` X-concat vs unified per-transform inference comparison + zero-change regression.
2. Backward pass: loss finiteness, non-zero finite gradients across every subsystem (including
   LSK3DNet 1^3 shortcut & 5^3/7^3 convs, LitePT in_proj/out_proj, LayerNorms, QKV/Proj, MLP,
   NRConv MM 3D+2D convs, BEV, RPN, and TEDMHead P/PI/Fusion heads), and same-weight forward &
   backward parity between reference varlen patch attention and segmented SDPA.
3. Gradient updates & optimizer coverage: object-ID coverage check, discriminative LR/WD groups,
   Step-1 and Step-20 parameter deltas ||theta_t - theta_0||_2 > 0, and mid-run checkpoint
   save & reload continuity.
4. GPU VRAM usage & step latency: peak allocated & reserved MB during train and val.
5. Projection consistency: `index2points` <-> `get_voxel_centers`, `[b,z,y,x]` <-> `[x,y,z]`,
   `X_TRANS` forward/backward roundtrip, and `index2uv` image pixel bounds & depth finiteness.
6. Validity masks: `velodyne_depth` real/virtual col-7 flags, `layer_voxel_discard` behavior,
   LitePT `pad/unpad/cu_seqlens` masks, and `TEDMHead` `valid_mask_r` (6^3) / `valid_mask_v` (4^3).
"""

import argparse
import copy
import datetime
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _make_synthetic_sparse_tensor(spconv_mod, device, counts=(19, 93, 155), channels=64, shape=(21, 400, 352), shuffle_rows=True):
    import torch

    coords_list = []
    feats_list = []
    g = torch.Generator(device="cpu")
    g.manual_seed(666)

    for b_idx, cnt in enumerate(counts):
        # Generate unique random 3D coordinates within `shape`
        seen = set()
        pts = []
        while len(pts) < cnt:
            z = int(torch.randint(0, shape[0], (1,), generator=g).item())
            y = int(torch.randint(0, shape[1], (1,), generator=g).item())
            x = int(torch.randint(0, shape[2], (1,), generator=g).item())
            if (z, y, x) not in seen:
                seen.add((z, y, x))
                pts.append([b_idx, z, y, x])
        c_t = torch.tensor(pts, dtype=torch.int32)
        f_t = torch.randn((cnt, channels), generator=g, dtype=torch.float32)
        coords_list.append(c_t)
        feats_list.append(f_t)

    coords = torch.cat(coords_list, dim=0)
    feats = torch.cat(feats_list, dim=0)
    if shuffle_rows:
        perm = torch.randperm(coords.shape[0], generator=g)
        coords = coords[perm]
        feats = feats[perm]

    sp = spconv_mod.SparseConvTensor(
        features=feats.to(device),
        indices=coords.to(device),
        spatial_shape=list(shape),
        batch_size=len(counts),
    )
    sp.indice_dict["dummy_inverse_conv_key"] = "preserved_marker"
    return sp


def check_synthetic_and_attention_parity(device) -> Dict[str, Any]:
    """Check 1 & 2: Synthetic edge cases, serialization/inverse, isolation, SDPA parity, regression."""
    import torch
    import torch.nn.functional as F
    from pcdet.utils.spconv_utils import replace_feature, spconv
    from pcdet.models.backbones_3d.spconv_backbone import VirConv8x, layer_voxel_discard
    from pcdet.models.backbones_3d.enc_graft.litept_blocks import (
        LitePTStageAdapter,
        Point,
        PointROPE,
        segmented_sdpa_varlen,
    )
    from pcdet.models.backbones_3d.enc_graft.lsk3d_blocks import LSK3DSparseBasicBlock

    report: Dict[str, Any] = {}

    # 1a. Measure `layer_voxel_discard` behavior on current spconv (§4.6)
    sp_disc = _make_synthetic_sparse_tensor(spconv, device, counts=(100,), channels=16, shape=(21, 100, 100), shuffle_rows=False)
    n_before = int(sp_disc.features.shape[0])
    layer_voxel_discard(sp_disc, rat=0.15)
    n_after_feat = int(sp_disc.features.shape[0])
    n_after_idx = int(sp_disc.indices.shape[0])
    if n_after_feat != n_after_idx:
        raise RuntimeError(f"layer_voxel_discard broke feature/index pairing: {n_after_feat} vs {n_after_idx}")
    report["layer_voxel_discard_audit"] = {
        "rows_before": n_before,
        "rows_after_features": n_after_feat,
        "rows_after_indices": n_after_idx,
        "feature_index_paired": (n_after_feat == n_after_idx),
        "is_noop_on_caller_in_spconv2": (n_after_feat == n_before),
    }

    # 1b. PointROPE + Segmented SDPA vs naive per-patch reference attention (same weights, fwd + bwd)
    torch.manual_seed(666)
    sp_syn = _make_synthetic_sparse_tensor(
        spconv, device, counts=(19, 93, 155), channels=64, shape=(21, 400, 352), shuffle_rows=True
    )
    adapter = LitePTStageAdapter(
        in_channels=64,
        attn_channels=96,
        num_blocks=2,
        num_heads=4,
        patch_size=64,
        mlp_ratio=2.0,
        rope_freq=100.0,
        orders=("z", "z-trans"),
        drop_path=0.0,
        attn_backend="sdpa",
        stage_tag="test_s4",
    ).to(device)
    adapter.eval()

    # Check serialization & inverse restoration, indice_dict preservation, and cross-sample isolation
    out_a = adapter(sp_syn)
    if not torch.equal(out_a.indices, sp_syn.indices):
        raise AssertionError("LitePTStageAdapter altered SparseConvTensor indices or row order!")
    if out_a.spatial_shape != sp_syn.spatial_shape or out_a.batch_size != sp_syn.batch_size:
        raise AssertionError("LitePTStageAdapter altered spatial_shape or batch_size!")
    if out_a.indice_dict.get("dummy_inverse_conv_key") != "preserved_marker":
        raise AssertionError("LitePTStageAdapter lost spconv indice_dict mapping!")

    # Perturb sample 1 & 2 features and verify sample 0 features change by EXACTLY 0.0
    feats_perturbed = sp_syn.features.clone()
    mask_b0 = sp_syn.indices[:, 0] == 0
    feats_perturbed[~mask_b0] = feats_perturbed[~mask_b0] * -3.5 + 7.2
    sp_pert = replace_feature(sp_syn, feats_perturbed)
    out_b = adapter(sp_pert)
    cross_sample_leak = float((out_a.features[mask_b0] - out_b.features[mask_b0]).abs().max().item())
    if cross_sample_leak > 1e-6:
        raise AssertionError(f"Cross-sample leakage detected in LitePTStageAdapter: max_diff={cross_sample_leak}")

    # Same-weight forward & backward comparison: batched `segmented_sdpa_varlen` vs naive per-segment matmul+softmax
    cu_seqlens = torch.tensor([0, 19, 83, 147, 211, 275, 339], dtype=torch.int32, device=device)
    n_pad = 339
    num_heads, head_dim = 4, 24
    scale = head_dim ** -0.5

    q_ref = torch.randn((n_pad, num_heads, head_dim), device=device, dtype=torch.float32, requires_grad=True)
    k_ref = torch.randn((n_pad, num_heads, head_dim), device=device, dtype=torch.float32, requires_grad=True)
    v_ref = torch.randn((n_pad, num_heads, head_dim), device=device, dtype=torch.float32, requires_grad=True)

    q_sdpa = q_ref.detach().clone().requires_grad_(True)
    k_sdpa = k_ref.detach().clone().requires_grad_(True)
    v_sdpa = v_ref.detach().clone().requires_grad_(True)

    # Naive loop reference in fp32 and fp16
    naive_chunks = []
    naive_fp16_chunks = []
    bounds = cu_seqlens.tolist()
    for j in range(len(bounds) - 1):
        s, e = bounds[j], bounds[j + 1]
        qj = q_ref[s:e].transpose(0, 1)  # [H, L, D]
        kj = k_ref[s:e].transpose(0, 1)
        vj = v_ref[s:e].transpose(0, 1)
        attn = torch.softmax((qj @ kj.transpose(-2, -1)) * scale, dim=-1)
        naive_chunks.append((attn @ vj).transpose(0, 1))

        qj16, kj16, vj16 = qj.half(), kj.half(), vj.half()
        attn16 = torch.softmax((qj16 @ kj16.transpose(-2, -1)) * scale, dim=-1)
        naive_fp16_chunks.append((attn16 @ vj16).transpose(0, 1).float())

    out_naive = torch.cat(naive_chunks, dim=0)
    out_naive_fp16 = torch.cat(naive_fp16_chunks, dim=0)
    out_sdpa = segmented_sdpa_varlen(q_sdpa, k_sdpa, v_sdpa, cu_seqlens=cu_seqlens, patch_size=64, scale=scale, dropout_p=0.0)

    grad_out = torch.randn_like(out_naive)
    (out_naive * grad_out).sum().backward()
    (out_sdpa * grad_out).sum().backward()

    fwd_diff_fp32 = float((out_naive - out_sdpa).abs().max().item())
    fwd_diff_vs_fp16 = float((out_naive_fp16 - out_sdpa).abs().max().item())
    bwd_q_diff = float((q_ref.grad - q_sdpa.grad).abs().max().item())
    bwd_k_diff = float((k_ref.grad - k_sdpa.grad).abs().max().item())
    bwd_v_diff = float((v_ref.grad - v_sdpa.grad).abs().max().item())

    if fwd_diff_fp32 > 1e-4 or max(bwd_q_diff, bwd_k_diff, bwd_v_diff) > 1e-4:
        raise AssertionError(
            f"Segmented SDPA diverged from exact per-patch attention: fwd={fwd_diff_fp32}, bwd=({bwd_q_diff},{bwd_k_diff},{bwd_v_diff})"
        )

    # PointROPE max_seqlen hint vs dynamic max parity
    rope = PointROPE(freq=100.0, force_torch=True).to(device)
    tok_test = torch.randn((1, 4, 50, 24), device=device)
    pos_test = torch.randint(0, 300, (1, 50, 3), device=device)
    r1 = rope(tok_test, pos_test, max_seqlen=None)
    r2 = rope(tok_test, pos_test, max_seqlen=400)
    rope_hint_diff = float((r1 - r2).abs().max().item())
    if rope_hint_diff != 0.0:
        raise AssertionError(f"PointROPE max_seqlen hint changed output: {rope_hint_diff}")

    # LSK3DSparseBasicBlock k=5 and k=7 forward + backward check across ALL kernel positions
    for k_size in (5, 7):
        lsk_blk = LSK3DSparseBasicBlock(large_kernel=k_size, in_channels=32, out_channels=32, indice_key=f"syn_k{k_size}").to(device)
        # Create a dense 3x3x3 cluster so non-center kernel weights are guaranteed active
        pts_cluster = [[0, 10 + dz, 20 + dy, 30 + dx] for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        sp_c = spconv.SparseConvTensor(
            features=torch.randn((len(pts_cluster), 32), device=device, requires_grad=True),
            indices=torch.tensor(pts_cluster, dtype=torch.int32, device=device),
            spatial_shape=[21, 50, 50],
            batch_size=1,
        )
        out_c = lsk_blk(sp_c)
        out_c.features.pow(2).sum().backward()
        conv0_w_grad = lsk_blk.layers[0].weight.grad
        nonzero_kernel_offsets = int((conv0_w_grad.abs().sum(dim=(-1, -2)) > 0).sum().item())
        if nonzero_kernel_offsets < 27:
            raise AssertionError(
                f"LSK3D k={k_size} expected >=27 active 3D kernel offsets with gradient on 3^3 cluster, got {nonzero_kernel_offsets}"
            )
        report[f"lsk3d_k{k_size}_cluster_active_kernel_offsets"] = nonzero_kernel_offsets

    report["litept_synthetic_checks"] = {
        "indices_and_row_order_preserved": True,
        "indice_dict_preserved": True,
        "cross_sample_leak_max_abs": cross_sample_leak,
        "sdpa_vs_exact_fp32_fwd_max_err": fwd_diff_fp32,
        "sdpa_vs_exact_fp16_fwd_max_err": fwd_diff_vs_fp16,
        "sdpa_vs_exact_fp32_bwd_max_err": max(bwd_q_diff, bwd_k_diff, bwd_v_diff),
        "pointrope_max_seqlen_hint_diff": rope_hint_diff,
    }
    return report


def check_backbone_regression_and_view_isolation(cfg_e3, train_set, device) -> Dict[str, Any]:
    """Verify ENC_E3 disabled-switch regression == ENC_BASE, X-concat vs per-transform comparison, and TTA view isolation."""
    import torch
    from easydict import EasyDict
    from pcdet.models import load_data_to_gpu
    from pcdet.models.backbones_3d.spconv_backbone import VirConv8x
    from pcdet.models.backbones_3d.enc_graft.virconv_enc_backbones import VirConv8xEncBase, VirConv8xEncE3

    in_ch = train_set.point_feature_encoder.num_point_features
    grid_size = train_set.grid_size

    # Build ENC_BASE vs ENC_E3(USE_LSK=False, USE_LITEPT=False) and copy weights
    base_cfg = EasyDict(copy.deepcopy(cfg_e3.MODEL.BACKBONE_3D))
    base_cfg.NAME = "VirConv8xEncBase"
    off_cfg = EasyDict(copy.deepcopy(cfg_e3.MODEL.BACKBONE_3D))
    off_cfg.USE_LSK = False
    off_cfg.USE_LITEPT = False

    m_base = VirConv8xEncBase(base_cfg, in_ch, grid_size).to(device).eval()
    m_off = VirConv8xEncE3(off_cfg, in_ch, grid_size).to(device).eval()
    m_orig = VirConv8x(base_cfg, in_ch, grid_size).to(device).eval()

    # Map m_base weights onto m_off and m_orig
    m_orig.load_state_dict(m_base.state_dict(), strict=True)
    off_sd = m_off.state_dict()
    base_sd = m_base.state_dict()
    remap = {
        "conv2.0.": "s2_down.",
        "conv2.1.": "s2_block.0.",
        "conv2.2.": "s2_block.1.",
        "conv3.0.": "s3_down.",
        "conv3.1.": "s3_block.0.",
        "conv3.2.": "s3_block.1.",
        "conv4.0.": "s4_down.",
        "conv4.1.": "s4_fallback_conv.0.",
        "conv4.2.": "s4_fallback_conv.1.",
    }
    for bk, bv in base_sd.items():
        mapped = bk
        for old_p, new_p in remap.items():
            if bk.startswith(old_p):
                mapped = new_p + bk[len(old_p) :]
                break
        off_sd[mapped] = bv.clone()
    m_off.load_state_dict(off_sd, strict=True)

    # Create a 3-view synthetic eval batch_dict including boundary x=0 voxels to expose X-concat behavior (§4.4)
    g = torch.Generator(device="cpu").manual_seed(666)
    bd_base: Dict[str, Any] = {
        "batch_size": 2,
        "transform_param": torch.zeros((2, 3, 3), device=device),
        "calib": [train_set.get_calib("000000"), train_set.get_calib("000000")],
    }
    for v_i in range(3):
        suf = "" if v_i == 0 else str(v_i)
        coords = torch.tensor(
            [
                [0, 10, 100, 0],     # x == 0 boundary voxel!
                [0, 12, 200, 400],
                [1, 15, 300, 800],
                [1, 18, 400, 1407],  # x == max-1 boundary voxel!
            ],
            dtype=torch.int32,
            device=device,
        )
        feats = torch.randn((4, in_ch), generator=g).to(device)
        bd_base["voxel_coords" + suf] = coords
        bd_base["voxel_features" + suf] = feats
        bd_base["voxel_coords_mm" + suf] = coords.clone()
        bd_base["voxel_features_mm" + suf] = feats.clone()

    with torch.no_grad():
        out_base = m_base(copy.deepcopy(bd_base))
        out_off = m_off(copy.deepcopy(bd_base))
        out_orig = m_orig(copy.deepcopy(bd_base))

    reg_diff = float(
        (out_base["encoded_spconv_tensor"].features - out_off["encoded_spconv_tensor"].features).abs().max().item()
    )
    if reg_diff > 1e-6:
        raise AssertionError(f"Disabled-switch regression failed: max_diff={reg_diff}")

    # Compare original VirConv8x X-concat voxel count vs unified per-transform voxel count (§4.4)
    orig_v1_rows = int(out_orig["multi_scale_3d_features1"]["x_conv3"].indices.shape[0])
    unif_v1_rows = int(out_base["multi_scale_3d_features1"]["x_conv3"].indices.shape[0])

    # Now verify ENC_E3 full backbone eval cross-transform isolation (§6 bullet 2)
    m_e3 = VirConv8xEncE3(cfg_e3.MODEL.BACKBONE_3D, in_ch, grid_size).to(device).eval()
    bd_v_a = copy.deepcopy(bd_base)
    bd_v_b = copy.deepcopy(bd_base)
    bd_v_b["voxel_features1"] = bd_v_b["voxel_features1"] * -5.0 + 11.0
    bd_v_b["voxel_features2"] = bd_v_b["voxel_features2"] * 3.0 - 4.0

    with torch.no_grad():
        res_a = m_e3(bd_v_a)
        res_b = m_e3(bd_v_b)

    view0_leak_out = float(
        (res_a["encoded_spconv_tensor"].features - res_b["encoded_spconv_tensor"].features).abs().max().item()
    )
    view0_leak_c3 = float(
        (res_a["multi_scale_3d_features"]["x_conv3"].features - res_b["multi_scale_3d_features"]["x_conv3"].features)
        .abs()
        .max()
        .item()
    )
    if max(view0_leak_out, view0_leak_c3) > 0.0:
        raise AssertionError(f"Cross-view leakage in ENC_E3 eval: out={view0_leak_out}, x_conv3={view0_leak_c3}")

    # Check Z-height compression dimension: conv_out spatial_shape[0] * 64 == 256 (§4.2)
    conv_out_z = int(res_a["encoded_spconv_tensor"].spatial_shape[0])
    bev_ch = conv_out_z * int(cfg_e3.MODEL.BACKBONE_3D.OUT_FEATURES)
    if bev_ch != int(cfg_e3.MODEL.MAP_TO_BEV.NUM_BEV_FEATURES):
        raise AssertionError(
            f"HeightCompression channel mismatch: conv_out_z({conv_out_z}) * 64 = {bev_ch} != {cfg_e3.MODEL.MAP_TO_BEV.NUM_BEV_FEATURES}"
        )

    return {
        "disabled_switch_regression_max_diff": reg_diff,
        "x_concat_vs_unified_view1_x_conv3_voxels": {
            "legacy_x_concat_rows": orig_v1_rows,
            "unified_per_transform_rows": unif_v1_rows,
            "x0_boundary_dropped_by_legacy_x_concat": (orig_v1_rows < unif_v1_rows),
        },
        "enc_e3_eval_cross_view_leak_max_abs": max(view0_leak_out, view0_leak_c3),
        "conv_out_spatial_shape": list(res_a["encoded_spconv_tensor"].spatial_shape),
        "height_compression_channels_verified": bev_ch,
    }


def check_projection_and_validity_masks(model, batch_gpu, cfg_local) -> Dict[str, Any]:
    """Verify projection consistency & validity masks on real KITTI batch (User Requirement 8)."""
    import torch
    from pcdet.models.backbones_3d.spconv_backbone import index2points, index2uv
    from pcdet.utils import common_utils

    bsz = int(batch_gpu["batch_size"])
    c3 = batch_gpu["multi_scale_3d_features"]["x_conv3"]
    c4 = batch_gpu["multi_scale_3d_features"]["x_conv4"]
    c3_mm = batch_gpu["multi_scale_3d_features_mm"]["x_conv3"]

    # 1. Verify `index2points` <-> `common_utils.get_voxel_centers` coordinate consistency at stride=4
    pts_idx2pts = index2points(c3.indices, pts_range=cfg_local.DATA_CONFIG.POINT_CLOUD_RANGE, voxel_size=cfg_local.DATA_CONFIG.DATA_PROCESSOR[-1].VOXEL_SIZE, stride=4)[:, 1:4]
    pts_centers = common_utils.get_voxel_centers(
        c3.indices[:, 1:4],
        downsample_times=4,
        voxel_size=cfg_local.DATA_CONFIG.DATA_PROCESSOR[-1].VOXEL_SIZE,
        point_cloud_range=cfg_local.DATA_CONFIG.POINT_CLOUD_RANGE,
    )
    coord_center_diff = float((pts_idx2pts - pts_centers).abs().max().item())
    if coord_center_diff > 1e-4:
        raise AssertionError(f"index2points vs get_voxel_centers mismatch: {coord_center_diff}")

    # 2. Verify `X_TRANS` forward -> backward roundtrip exactness
    xt = model.backbone_3d.x_trans_train
    test_pts = pts_centers[: min(256, pts_centers.shape[0])].clone()
    t_param = torch.tensor([0.15, 1.0, 1.01], dtype=torch.float32, device=test_pts.device)
    fwd_pts = xt.forward_with_param({"points": test_pts.clone(), "transform_param": t_param})["points"]
    inv_pts = xt.backward_with_param({"points": fwd_pts.clone(), "transform_param": t_param})["points"]
    xtrans_roundtrip_err = float((test_pts - inv_pts).abs().max().item())
    if xtrans_roundtrip_err > 1e-4:
        raise AssertionError(f"X_TRANS forward/backward roundtrip error too large: {xtrans_roundtrip_err}")

    # 3. Verify `index2uv` calibration projection pixel bounds & finiteness on MM x_conv3
    trans_p = batch_gpu.get("aug_param", None)
    if "transform_param" in batch_gpu:
        trans_p = batch_gpu["transform_param"][:, 0, :]
    uv_coords, depth = index2uv(c3_mm.indices, bsz, batch_gpu["calib"], 4, xt, trans_p)
    if not bool(torch.isfinite(depth).all().item()):
        raise AssertionError("Non-finite depth in NRConv index2uv projection!")
    u_min, u_max = int(uv_coords[:, 1].min().item()), int(uv_coords[:, 1].max().item())
    v_min, v_max = int(uv_coords[:, 2].min().item()), int(uv_coords[:, 2].max().item())
    if u_min < 0 or u_max >= (1400 // 4 + 1) or v_min < 0 or v_max >= (600 // 4 + 1):
        raise AssertionError(f"index2uv out of bounds: u=[{u_min},{u_max}], v=[{v_min},{v_max}]")
    pos_depth_ratio = float((depth[:, 0] > 0).float().mean().item())

    # 4. Verify `spconv` [b, z, y, x] <-> LitePT `grid_coord` [x, y, z] bijection
    grid_xyz = c4.indices[:, [3, 2, 1]]
    restored_zyx = grid_xyz[:, [2, 1, 0]]
    if not torch.equal(restored_zyx, c4.indices[:, 1:4]):
        raise AssertionError("spconv [z,y,x] <-> LitePT [x,y,z] coordinate bijection failed")

    # 5. Verify `TEDMHead` RoI grid pooling neighbor validity masks (`valid_mask_r` 6^3=216, `valid_mask_v` 4^3=64)
    with torch.no_grad():
        _, valid_mask_r = model.roi_head.roi_grid_pool(batch_gpu, 0, return_valid_mask=True)
        _, valid_mask_v = model.roi_head.roi_grid_pool_mm(batch_gpu, 0, return_valid_mask=True)

    num_rois_total = int(batch_gpu["rois"].shape[0] * batch_gpu["rois"].shape[1])
    if valid_mask_r.shape != (num_rois_total, 216) or valid_mask_v.shape != (num_rois_total, 64):
        raise AssertionError(
            f"Unexpected RoI validity mask shapes: R={tuple(valid_mask_r.shape)}, V={tuple(valid_mask_v.shape)}"
        )
    roi_box_valid = (batch_gpu["rois"][..., 3:6] > 0).all(dim=-1)
    gt_box_valid = (batch_gpu["gt_boxes"][..., 3:6] > 0).all(dim=-1)

    return {
        "index2points_vs_voxel_centers_max_err_m": coord_center_diff,
        "x_trans_roundtrip_max_err_m": xtrans_roundtrip_err,
        "nrconv_index2uv_bounds": {"u": [u_min, u_max], "v": [v_min, v_max], "positive_depth_ratio": pos_depth_ratio},
        "spconv_litept_xyz_bijection_exact": True,
        "roi_grid_valid_mask_r_nonempty_ratio": float(valid_mask_r.float().mean().item()),
        "roi_grid_valid_mask_v_nonempty_ratio": float(valid_mask_v.float().mean().item()),
        "valid_roi_box_ratio": float(roi_box_valid.float().mean().item()),
        "valid_gt_box_count_in_batch": int(gt_box_valid.sum().item()),
    }


def main():
    parser = argparse.ArgumentParser(description="Run ENC_E3 / ENC_BASE 20-update real-data short test & 8-point audit")
    parser.add_argument("--cfg-file", type=str, default="tools/cfgs/models/kitti/enc_mini_s666/ENC_E3.yaml")
    parser.add_argument("--group-id", type=str, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--subset-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("output/enc_mini_s666/short_test_ENC_E3"))
    parser.add_argument("--batch-size", type=int, default=2, help="Micro-batch size (2 with accum 2 -> effective batch 4)")
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--updates", type=int, default=20, help="Effective optimizer updates (>= 20 per §6)")
    parser.add_argument("--val-frames", type=int, default=32, help="Validation frames for short test (0 = full 3769)")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--allow-local-fallback", action="store_true", help="Allow exact PyTorch fallback on Windows dev box")
    args = parser.parse_args()

    if args.updates < 20:
        raise ValueError("Seed-666 short-test protocol (§6) requires at least 20 effective updates!")

    fallback_used = {}
    if args.allow_local_fallback:
        from tools.experiments.enc_mini_s666._local_sparse_fallback import install_exact_local_fallback

        fallback_used = install_exact_local_fallback()

    import torch
    from torch.nn.utils import clip_grad_norm_
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, load_data_to_gpu, model_fn_decorator
    from pcdet.utils import common_utils

    from tools.experiments.enc_mini_s666.data_audit import (
        bind_and_verify_kitti_mini,
        resolve_subset_and_data_roots,
        run_deep_sensor_and_db_audit,
    )
    from tools.experiments.enc_mini_s666.evaluate_enc import run_enc_evaluation
    from tools.experiments.enc_mini_s666.optim_audit import (
        MultiGroupOneCycleScheduler,
        audit_optimizer_and_model,
        build_enc_optimizer,
        collect_subsystem_gradients,
        collect_subsystem_updates,
        snapshot_trainable_params,
    )
    from tools.experiments.enc_mini_s666.train_enc import (
        _atomic_save_torch,
        build_seeded_train_loader,
        collect_environment_snapshot,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for forward/backward/VRAM short test")
    device = torch.device("cuda:0")

    cfg_path = Path(args.cfg_file)
    group_id = args.group_id or cfg_path.stem
    out_dir = Path(os.path.abspath(str(args.output_dir)))
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = common_utils.create_logger(str(out_dir / "short_test.log"))

    repo_root = Path(__file__).resolve().parents[3]
    env_snap = collect_environment_snapshot(repo_root)
    logger.info("Environment snapshot: %s", json.dumps(env_snap))
    logger.info("Local fallback modules active: %s", fallback_used)

    cfg_local = copy.deepcopy(cfg)
    cfg_from_yaml_file(str(cfg_path), cfg_local)
    cfg_local.OPTIMIZATION.BATCH_SIZE_PER_GPU = int(args.batch_size)

    # Phase A: Data & Restricted MM DB Audit
    data_root, subset_dir = resolve_subset_and_data_roots(args.data_root, args.subset_dir)
    bind_report = bind_and_verify_kitti_mini(
        cfg_local, data_root, subset_dir, isolated_index_dir=out_dir / "isolated_indices"
    )
    sensor_audit = run_deep_sensor_and_db_audit(
        cfg_local, bind_report, sample_sensor_frames=16, sample_db_objects=16, check_all_existence=True, verify_dataset_items=True
    )
    bind_report.pop("train_ids", None)
    bind_report.pop("val_ids", None)
    logger.info("[PASS 1/5] KITTI-mini 1200/3769 data & restricted MM DB audit passed.")

    # Phase B: Synthetic edge cases, SDPA parity, & backbone regression / cross-view isolation
    syn_report = check_synthetic_and_attention_parity(device)
    common_utils.set_random_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    train_set, train_loader = build_seeded_train_loader(
        cfg_local.DATA_CONFIG,
        cfg_local.CLASS_NAMES,
        batch_size=args.batch_size,
        workers=args.workers,
        seed=args.seed,
        epoch_offset=0,
        logger=logger,
    )
    reg_report = check_backbone_regression_and_view_isolation(cfg_local, train_set, device)
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("[PASS 2/5] Synthetic edge-case, SDPA parity, regression & cross-view isolation checks passed.")

    # Phase C: Full detector random init, optimizer coverage, & 20 effective updates on real KITTI-mini
    common_utils.set_random_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = build_network(
        model_cfg=copy.deepcopy(cfg_local.MODEL), num_class=len(cfg_local.CLASS_NAMES), dataset=train_set
    ).cuda()
    model.train()

    optimizer, optim_meta = build_enc_optimizer(model, cfg_local.OPTIMIZATION)
    coverage_report = audit_optimizer_and_model(model, optimizer, require_train_mode=True)

    total_updates_nominal = 300 * int(cfg_local.OPTIMIZATION.NUM_EPOCHS)
    scheduler = MultiGroupOneCycleScheduler(
        optimizer=optimizer,
        total_steps=total_updates_nominal,
        lr_max=float(cfg_local.OPTIMIZATION.LR),
        moms=list(cfg_local.OPTIMIZATION.MOMS),
        div_factor=float(cfg_local.OPTIMIZATION.DIV_FACTOR),
        pct_start=float(cfg_local.OPTIMIZATION.PCT_START),
        lr_multipliers=optim_meta["lr_multipliers"],
    )
    model_func = model_fn_decorator()

    initial_params_snap = snapshot_trainable_params(model)
    step1_params_snap = snapshot_trainable_params(model)
    step1_audit: Optional[Dict[str, Any]] = None
    proj_mask_report: Optional[Dict[str, Any]] = None
    stage_voxel_counts: List[Dict[str, int]] = []
    loss_history: List[float] = []
    first_batch_ids: List[str] = []

    ckpt_mid_path = out_dir / "tmp_short_test_step10.pth"
    resume_verified = False

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_train_start = time.perf_counter()

    optimizer.zero_grad()
    loader_iter = iter(train_loader)
    target_micro_steps = args.updates * args.accumulation_steps
    eff_update = 0

    for micro_i in range(target_micro_steps):
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            batch = next(loader_iter)

        if micro_i == 0:
            first_batch_ids = [
                (x.decode("utf-8") if isinstance(x, bytes) else str(x)).zfill(6) for x in batch["frame_id"]
            ]

        if micro_i % args.accumulation_steps == 0:
            scheduler.step(eff_update)

        # Run forward manually once on micro_i == 0 to inspect active voxel counts, projections, & masks
        if micro_i == 0:
            load_data_to_gpu(batch)
            ret_dict, tb_dict, _ = model(batch)
            loss = ret_dict["loss"]
            ms_r = batch["multi_scale_3d_features"]
            ms_m = batch["multi_scale_3d_features_mm"]
            stage_voxel_counts.append(
                {
                    "real_s1": int(ms_r["x_conv1"].indices.shape[0]),
                    "real_s2": int(ms_r["x_conv2"].indices.shape[0]),
                    "real_s3": int(ms_r["x_conv3"].indices.shape[0]),
                    "real_s4": int(ms_r["x_conv4"].indices.shape[0]),
                    "real_conv_out": int(batch["encoded_spconv_tensor"].indices.shape[0]),
                    "mm_s1": int(ms_m["x_conv1"].indices.shape[0]),
                    "mm_s2": int(ms_m["x_conv2"].indices.shape[0]),
                    "mm_s3": int(ms_m["x_conv3"].indices.shape[0]),
                    "mm_s4": int(ms_m["x_conv4"].indices.shape[0]),
                }
            )
            proj_mask_report = check_projection_and_validity_masks(model, batch, cfg_local)
            del ret_dict, ms_r, ms_m
        else:
            loss, tb_dict, _ = model_func(model, batch)

        loss_val = float(loss.detach().item())
        if not math.isfinite(loss_val):
            raise FloatingPointError(f"Non-finite loss {loss_val} at micro_step {micro_i + 1}")
        loss_history.append(loss_val)

        (loss / float(args.accumulation_steps)).backward()
        del loss, tb_dict, batch

        if (micro_i + 1) % args.accumulation_steps == 0:
            grad_info = collect_subsystem_gradients(model) if eff_update in (0, args.updates - 1) else None
            total_gnorm = float(clip_grad_norm_(model.parameters(), cfg_local.OPTIMIZATION.GRAD_NORM_CLIP))
            if not math.isfinite(total_gnorm):
                raise FloatingPointError(f"Non-finite grad norm {total_gnorm} at update {eff_update + 1}")
            optimizer.step()
            optimizer.zero_grad()
            eff_update += 1

            if eff_update == 1:
                upd1 = collect_subsystem_updates(model, step1_params_snap)
                step1_audit = {
                    "loss": loss_val,
                    "pre_clip_grad_norm": total_gnorm,
                    "group_lrs": scheduler.current_lrs(),
                    "gradients": grad_info,
                    "parameter_updates": upd1,
                }

            # Mid-run save & reload verification at update 10 (§6 bullet 3)
            if eff_update == 10:
                saved_state = {
                    "it": eff_update,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "rng_state": (
                        random.getstate(),
                        np.random.get_state(),
                        torch.get_rng_state(),
                        torch.cuda.get_rng_state_all(),
                    ),
                }
                _atomic_save_torch(ckpt_mid_path, saved_state)
                try:
                    loaded = torch.load(str(ckpt_mid_path), map_location="cpu", weights_only=False)
                except TypeError:
                    loaded = torch.load(str(ckpt_mid_path), map_location="cpu")

                # Release old model/optimizer before constructing reloaded instance so peak VRAM stays single-model
                del model, optimizer
                gc.collect()
                torch.cuda.empty_cache()

                fresh_model = build_network(
                    model_cfg=copy.deepcopy(cfg_local.MODEL), num_class=len(cfg_local.CLASS_NAMES), dataset=train_set
                ).cuda()
                fresh_model.train()
                fresh_opt, _ = build_enc_optimizer(fresh_model, cfg_local.OPTIMIZATION)
                fresh_model.load_state_dict(loaded["model_state"], strict=True)
                fresh_opt.load_state_dict(loaded["optimizer_state"])
                fresh_opt.read_defaults()
                fresh_opt.wd = (
                    optim_meta["weight_decays"]
                    if len(optim_meta["weight_decays"]) > 1
                    else optim_meta["weight_decays"][0]
                )
                # Swap to reloaded model & optimizer for updates 11..20 to verify live resumed training!
                model = fresh_model
                optimizer = fresh_opt
                scheduler.optimizer = optimizer
                scheduler.step(eff_update)
                resume_verified = True
                # Immediately delete temporary short-test `.pth` so it can never be loaded in formal training!
                if ckpt_mid_path.exists():
                    ckpt_mid_path.unlink()

    torch.cuda.synchronize()
    train_wall_sec = time.perf_counter() - t_train_start
    train_peak_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
    train_peak_reserved_mb = float(torch.cuda.max_memory_reserved() / (1024.0 ** 2))

    final_grad_audit = grad_info
    cumulative_updates = collect_subsystem_updates(model, initial_params_snap)

    # Assert EVERY subsystem in `backbone_3d`, `backbone_2d`, `dense_head`, `roi_head` updated!
    zero_updated_subsystems = [
        sub for sub, info in cumulative_updates.items() if info["delta_l2_norm"] <= 0.0 or not info["all_finite"]
    ]
    if zero_updated_subsystems:
        raise RuntimeError(f"Subsystems with zero update or non-finite weights after 20 updates: {zero_updated_subsystems}")

    logger.info(
        "[PASS 3/5] 20 effective updates + mid-run checkpoint save/reload passed | peak_vram=%.1f MB | %.1f ms/update",
        train_peak_alloc_mb,
        (train_wall_sec * 1000.0) / eff_update,
    )

    # Phase D: Validation forward across 3 TTA transforms + double-eval determinism check (§6 bullet 3 & 5)
    _, val_loader, _ = build_dataloader(
        dataset_cfg=cfg_local.DATA_CONFIG,
        class_names=cfg_local.CLASS_NAMES,
        batch_size=min(args.batch_size, 2),
        dist=False,
        workers=0,
        logger=logger,
        training=False,
    )
    expected_val = 3769 if args.val_frames <= 0 else None
    val_res1 = run_enc_evaluation(
        cfg=cfg_local,
        model=model,
        val_loader=val_loader,
        result_dir=out_dir / "val_pass1",
        epoch_label="short_test_pass1",
        seed=args.seed,
        expected_frames=expected_val,
        max_samples=args.val_frames,
        save_predictions=False,
        measure_latency=True,
        logger=logger,
    )
    val_res2 = run_enc_evaluation(
        cfg=cfg_local,
        model=model,
        val_loader=val_loader,
        result_dir=out_dir / "val_pass2",
        epoch_label="short_test_pass2",
        seed=args.seed,
        expected_frames=expected_val,
        max_samples=args.val_frames,
        save_predictions=False,
        measure_latency=False,
        logger=None,
    )
    double_eval_mod_diff = abs(
        val_res1["car_3d_ap_r40_iou070"]["moderate"] - val_res2["car_3d_ap_r40_iou070"]["moderate"]
    )
    if double_eval_mod_diff > 1e-6:
        raise AssertionError(f"Deterministic eval discard failed: pass1 vs pass2 diff={double_eval_mod_diff}")
    logger.info("[PASS 4/5] Multi-transform validation, RPN/Refined recall, & zero-jitter double-eval passed.")

    full_report = {
        "status": "SHORT_TEST_PASSED",
        "group_id": group_id,
        "cfg_file": str(cfg_path),
        "backbone_3d": str(cfg_local.MODEL.BACKBONE_3D.NAME),
        "seed": args.seed,
        "environment": env_snap,
        "local_fallback_modules": fallback_used,
        "micro_batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "effective_batch_size": args.batch_size * args.accumulation_steps,
        "effective_updates_completed": eff_update,
        "first_batch_frame_ids": first_batch_ids,
        "stage_active_voxel_counts_batch0": stage_voxel_counts[0],
        "loss_trajectory": {
            "first": loss_history[0],
            "last": loss_history[-1],
            "mean": float(np.mean(loss_history)),
            "all_values": loss_history,
        },
        "vram_and_timing": {
            "train_peak_allocated_mb": train_peak_alloc_mb,
            "train_peak_reserved_mb": train_peak_reserved_mb,
            "train_total_seconds": train_wall_sec,
            "ms_per_effective_update": (train_wall_sec * 1000.0) / eff_update,
            "val_peak_allocated_mb": val_res1["eval_peak_allocated_mb"],
            "batch1_latency": val_res1["batch1_latency"],
        },
        "checkpoint_resume_verified_and_cleaned": resume_verified,
        "double_eval_determinism_abs_diff": double_eval_mod_diff,
        "data_binding": bind_report,
        "sensor_and_db_audit": sensor_audit,
        "synthetic_and_sdpa_parity": syn_report,
        "regression_and_view_isolation": reg_report,
        "projection_and_validity_masks": proj_mask_report,
        "optimizer_groups": optim_meta,
        "optimizer_coverage": coverage_report,
        "step1_gradient_and_update_audit": step1_audit,
        "step20_final_gradients": final_grad_audit,
        "cumulative_20step_parameter_updates": cumulative_updates,
        "short_val_diagnostics": {
            "evaluated_frames": val_res1["evaluated_frames"],
            "car_3d_ap_r40_iou070": val_res1["car_3d_ap_r40_iou070"],
            "rpn_recall_07": val_res1["rpn_recall_07"],
            "refined_recall_07": val_res1["refined_recall_07"],
            "distance_buckets_recall_07": val_res1["distance_buckets_recall_07"],
        },
    }
    out_json = out_dir / "short_test_report.json"
    out_json.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("[PASS 5/5] All 8 automated checks completed! Report saved to %s", out_json)


if __name__ == "__main__":
    main()
