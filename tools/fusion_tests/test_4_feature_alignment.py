"""Test 4: Verify Projector bilinear grid_sample patch-center alignment (< 1e-3 error).

Checks that sampling at pixel center (u = 14*i + 7, v = 14*j + 7) (or scaled by s)
returns the exact token (i, j) across:
  1. Synthetic unique-valued token grids with single-frame & multi-frame right/bottom batch padding,
  2. Real cached DINOv2 ViT-S/14 fp16->fp32 features,
  3. Scale = 1.0 and Scale = 2.0.
"""
import argparse
from pathlib import Path
import sys
import types

import numpy as np
import torch


def _install_spconv_stub_if_missing():
    """Allow importing pcdet.models.fusion.projector without spconv installed."""
    try:
        import spconv  # noqa: F401
    except ImportError:
        sp = types.ModuleType('spconv')
        sp_conv = types.ModuleType('spconv.conv')
        sp_conv.SparseConvolution = type('SparseConvolution', (), {})
        sp.conv = sp_conv
        sp.SparseModule = torch.nn.Module
        sys.modules['spconv'] = sp
        sys.modules['spconv.conv'] = sp_conv


def run_feature_alignment_test(cached_npy=None):
    from tools.fusion_tests._env_stubs import ensure_importable_for_cpu_or_uncompiled_env
    ensure_importable_for_cpu_or_uncompiled_env()
    _install_spconv_stub_if_missing()

    from pcdet.models.fusion.projector import PointImageProjector

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    stride = 14

    # Construct an identity pinhole-like 3x4 projection matrix P so raw_xyz = [u * z, v * z, z] projects to (u, v, z):
    # p = P @ [x, y, z, 1]^T = [x, y, z]^T -> u = x / z, v = y / z, depth = z
    P_identity = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=torch.float32, device=device)

    max_err_all = 0.0

    # Case 1: Batched multi-frame feature maps with DIFFERENT valid widths/heights (right/bottom batch zero-padding)
    for scale in (1.0, 2.0):
        projector = PointImageProjector(stride=stride, scale=scale, min_depth=0.1, mask_synthetic_regions=True)

        # Frame 0: H_orig=370, W_orig=1224 -> at scale=1: Hf=27, Wf=88; Frame 1: H_orig=375, W_orig=1242 -> Hf=27, Wf=89
        orig_shapes = torch.tensor([[370.0, 1224.0], [375.0, 1242.0]], dtype=torch.float32, device=device)
        hf0 = int(np.ceil(370.0 * scale / stride))
        wf0 = int(np.ceil(1224.0 * scale / stride))
        hf1 = int(np.ceil(375.0 * scale / stride))
        wf1 = int(np.ceil(1242.0 * scale / stride))
        hf_batch = max(hf0, hf1) + 2  # Add extra right/bottom batch padding on purpose
        wf_batch = max(wf0, wf1) + 3

        channels = 64
        torch.manual_seed(42)
        feat_b0 = torch.randn(channels, hf0, wf0, device=device, dtype=torch.float32)
        feat_b1 = torch.randn(channels, hf1, wf1, device=device, dtype=torch.float32)

        batched_feat = torch.zeros((2, channels, hf_batch, wf_batch), device=device, dtype=torch.float32)
        batched_feat[0, :, :hf0, :wf0] = feat_b0
        batched_feat[1, :, :hf1, :wf1] = feat_b1

        batch_dict = {
            'calib_P': P_identity.unsqueeze(0).repeat(2, 1, 1),
            'ori_image_shape': orig_shapes,
            'fusion_aug_param': torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]], device=device),
            'fusion_aug_translation': torch.zeros((2, 3), device=device),
        }

        for b, (cur_feat, ori_hw) in enumerate(((feat_b0, (370.0, 1224.0)), (feat_b1, (375.0, 1242.0)))):
            _, hf_cur, wf_cur = cur_feat.shape
            jj, ii = torch.meshgrid(
                torch.arange(hf_cur, device=device, dtype=torch.float32),
                torch.arange(wf_cur, device=device, dtype=torch.float32),
            )
            # Scaled pixel coordinates of patch centers: (14*i + 7, 14*j + 7)
            u_orig = (stride * ii + stride * 0.5) / scale
            v_orig = (stride * jj + stride * 0.5) / scale
            inside_orig = (u_orig < ori_hw[1]) & (v_orig < ori_hw[0])

            u_valid = u_orig[inside_orig]
            v_valid = v_orig[inside_orig]
            z_valid = torch.full_like(u_valid, 15.0)
            xyz = torch.stack([u_valid * z_valid, v_valid * z_valid, z_valid], dim=-1)
            b_idx = torch.full((xyz.shape[0],), b, dtype=torch.long, device=device)

            sampled, valid_mask, aux = projector(xyz, b_idx, batch_dict, batched_feat)
            if not torch.all(valid_mask):
                raise AssertionError(f'Expected all interior patch centers to be valid (scale={scale}, batch={b})')

            expected = cur_feat[:, inside_orig].transpose(0, 1)  # (N_valid, C)
            err = float((sampled - expected).abs().max().item())
            max_err_all = max(max_err_all, err)
            if err >= 1e-3:
                raise AssertionError(f'Patch center alignment error {err:.3e} >= 1e-3 (scale={scale}, batch={b})')

    # Case 2: Real cached DINOv2 ViT-S/14 feature map if available
    real_err = None
    if cached_npy is not None and Path(cached_npy).is_file():
        arr = np.load(str(cached_npy)).astype(np.float32)  # (384, Hf, Wf)
        real_feat = torch.from_numpy(arr).unsqueeze(0).to(device)
        _, _, hf_r, wf_r = real_feat.shape
        projector = PointImageProjector(stride=stride, scale=1.0, min_depth=0.1, mask_synthetic_regions=False)
        # Use original image size covering interior patches (Hf-1)*14, (Wf-1)*14
        ori_h, ori_w = (hf_r - 1) * stride, (wf_r - 1) * stride
        b_dict = {
            'calib_P': P_identity.unsqueeze(0),
            'ori_image_shape': torch.tensor([[float(ori_h), float(ori_w)]], device=device),
        }
        jj, ii = torch.meshgrid(
            torch.arange(hf_r - 1, device=device, dtype=torch.float32),
            torch.arange(wf_r - 1, device=device, dtype=torch.float32),
        )
        u_c = (stride * ii + 7.0).reshape(-1)
        v_c = (stride * jj + 7.0).reshape(-1)
        z_c = torch.full_like(u_c, 10.0)
        xyz_c = torch.stack([u_c * z_c, v_c * z_c, z_c], dim=-1)
        b_idx_c = torch.zeros((xyz_c.shape[0],), dtype=torch.long, device=device)

        sampled_r, valid_r, _ = projector(xyz_c, b_idx_c, b_dict, real_feat)
        assert torch.all(valid_r)
        expected_r = real_feat[0, :, :hf_r - 1, :wf_r - 1].reshape(384, -1).transpose(0, 1)
        real_err = float((sampled_r - expected_r).abs().max().item())
        max_err_all = max(max_err_all, real_err)
        if real_err >= 1e-3:
            raise AssertionError(f'Real DINOv2 patch center error {real_err:.3e} >= 1e-3')

    print(f'[Test 4 PASS] max_synthetic_err={max_err_all:.3e}, '
          f'real_dinov2_err={real_err if real_err is not None else "N/A"} (threshold < 1.0e-3)', flush=True)
    return max_err_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--cached-npy',
        type=Path,
        default=Path('output/fusion_tests/cache_smoke/training/image_feat_dinov2_vits14_s1.0/000000.npy'),
    )
    args = parser.parse_args()
    run_feature_alignment_test(cached_npy=args.cached_npy)


if __name__ == '__main__':
    main()
