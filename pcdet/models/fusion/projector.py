"""Unified 3D-to-2D Point/Voxel/Grid-Point Projector with inverse augmentation, masking, and bilinear sampling."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...utils.aug_utils import invert_lidar_aug_torch
from ...utils.virtual_semantic import PIXEL_STRIDE, image_projection


class PointImageProjector(nn.Module):
    """
    Unified Projector shared across L1, L2, and L3:
      1. Exact inverse global LiDAR augmentation (subtract translation -> divide scale -> undo flip/rotation).
      2. Project to rectified camera image plane via 3x4 projection matrix P (row 2 = rect z depth).
      3. Validity mask: depth > min_depth, 0 <= u < W_img, 0 <= v < H_img, and invalid_region_grid == 0.
      4. Bilinear grid_sample(align_corners=False) with x_n = 2*(u*scale)/W_pad - 1, y_n = 2*(v*scale)/H_pad - 1.
      5. Zero out invalid features.
    """

    def __init__(self, stride=14, scale=1.0, min_depth=0.1, mask_synthetic_regions=True,
                 invalid_grid_stride=PIXEL_STRIDE):
        super().__init__()
        self.stride = int(stride)
        self.scale = float(scale)
        self.min_depth = float(min_depth)
        self.mask_synthetic_regions = bool(mask_synthetic_regions)
        self.invalid_grid_stride = int(invalid_grid_stride)

    def _get_projection_matrices(self, batch_dict, device, dtype):
        if 'calib_P' in batch_dict:
            return batch_dict['calib_P'].to(device=device, dtype=dtype)
        if 'semantic_projection' in batch_dict:
            return batch_dict['semantic_projection'].to(device=device, dtype=dtype)
        if 'calib' in batch_dict:
            mats = [torch.from_numpy(image_projection(c)) for c in batch_dict['calib']]
            return torch.stack(mats, dim=0).to(device=device, dtype=dtype)
        raise KeyError("batch_dict must contain 'calib_P', 'semantic_projection', or 'calib'")

    def _get_original_image_shapes(self, batch_dict, device, dtype):
        if 'ori_image_shape' in batch_dict:
            return batch_dict['ori_image_shape'].to(device=device, dtype=dtype)
        if 'semantic_image_shape' in batch_dict:
            return batch_dict['semantic_image_shape'].to(device=device, dtype=dtype)
        if 'image_shape' in batch_dict:
            shp = batch_dict['image_shape']
            if torch.is_tensor(shp):
                return shp.to(device=device, dtype=dtype)
            return torch.as_tensor(shp, device=device, dtype=dtype)
        raise KeyError("batch_dict must contain 'ori_image_shape', 'semantic_image_shape', or 'image_shape'")

    def forward(self, xyz, batch_idx, batch_dict, image_feat):
        """
        Args:
            xyz: (N, 3) augmented LiDAR coordinates.
            batch_idx: (N,) batch indices in [0, B).
            batch_dict: dict containing calibration, original image shapes, aug params, and optional invalid grid.
            image_feat: (B, C, Hf, Wf) feature map (right/bottom zero-padded to 14x and batch max HW).
        Returns:
            feat: (N, C) sampled image features (0 at invalid positions).
            valid: (N,) bool validity mask.
            aux: dict with 'depth' (N,), 'uv' (N, 2), and 'raw_xyz' (N, 3).
        """
        num_pts = xyz.shape[0]
        batch_size, channels, hf, wf = image_feat.shape
        device = image_feat.device
        dtype = image_feat.dtype

        if num_pts == 0:
            empty_feat = image_feat.new_zeros((0, channels))
            empty_valid = torch.zeros((0,), dtype=torch.bool, device=device)
            aux = {
                'depth': image_feat.new_zeros((0,)),
                'uv': image_feat.new_zeros((0, 2)),
                'raw_xyz': xyz.to(device=device, dtype=dtype),
            }
            return empty_feat, empty_valid, aux

        b_idx = batch_idx.long().to(device=device)
        pts_xyz = xyz.to(device=device, dtype=torch.float32)

        # 1. Inverse global augmentation
        aug_param = batch_dict.get('fusion_aug_param', batch_dict.get('aug_param', None))
        translation = batch_dict.get('fusion_aug_translation', batch_dict.get('semantic_translation', None))
        raw_xyz = invert_lidar_aug_torch(pts_xyz, b_idx, aug_param=aug_param, translation=translation)

        # 2. Project to image plane: p = P @ [x, y, z, 1]
        proj_mats = self._get_projection_matrices(batch_dict, device=device, dtype=torch.float32)
        p_per_pt = proj_mats[b_idx]  # (N, 3, 4)
        proj_xyz = torch.bmm(p_per_pt[:, :, :3], raw_xyz.unsqueeze(-1)).squeeze(-1) + p_per_pt[:, :, 3]
        depth = proj_xyz[:, 2]

        safe_depth = torch.where(depth.abs() > 1e-6, depth, torch.ones_like(depth))
        u = proj_xyz[:, 0] / safe_depth
        v = proj_xyz[:, 1] / safe_depth
        uv = torch.stack([u, v], dim=-1)

        # 3. Validity mask: depth > 0.1, inside original [0, W_img) x [0, H_img), and not in excluded synthetic grid
        ori_hw = self._get_original_image_shapes(batch_dict, device=device, dtype=torch.float32)
        h_img = ori_hw[b_idx, 0]
        w_img = ori_hw[b_idx, 1]

        valid = (
            (depth > self.min_depth)
            & (u >= 0.0) & (u < w_img)
            & (v >= 0.0) & (v < h_img)
            & torch.isfinite(u) & torch.isfinite(v)
        )

        if self.mask_synthetic_regions:
            invalid_grid = batch_dict.get('image_invalid_grid', None)
            if invalid_grid is None and 'semantic_pixels' in batch_dict:
                invalid_grid = batch_dict['semantic_pixels'][..., -1]
            if invalid_grid is not None:
                hg, wg = invalid_grid.shape[1], invalid_grid.shape[2]
                gx = torch.clamp(u.floor().long() // self.invalid_grid_stride, min=0, max=wg - 1)
                gy = torch.clamp(v.floor().long() // self.invalid_grid_stride, min=0, max=hg - 1)
                in_synthetic_region = invalid_grid[b_idx, gy, gx] > 0.5
                valid = valid & (~in_synthetic_region)

        # 4. Bilinear sampling with exact patch-center alignment:
        #    x_n = 2 * (u * scale) / W_pad - 1, y_n = 2 * (v * scale) / H_pad - 1, where W_pad = stride * Wf
        w_pad = float(self.stride * wf)
        h_pad = float(self.stride * hf)
        x_n = 2.0 * (u * self.scale) / w_pad - 1.0
        y_n = 2.0 * (v * self.scale) / h_pad - 1.0

        # Keep out-of-range invalid coordinates safe at 0.0 before grid_sample, then mask output by valid
        x_safe = torch.where(valid, x_n, torch.zeros_like(x_n)).to(dtype=dtype)
        y_safe = torch.where(valid, y_n, torch.zeros_like(y_n)).to(dtype=dtype)

        feat = image_feat.new_zeros((num_pts, channels))
        for b in range(batch_size):
            mask_b = (b_idx == b)
            if not torch.any(mask_b):
                continue
            grid_b = torch.stack([x_safe[mask_b], y_safe[mask_b]], dim=-1).view(1, -1, 1, 2)
            sampled_b = F.grid_sample(
                image_feat[b:b + 1],
                grid_b,
                mode='bilinear',
                padding_mode='zeros',
                align_corners=False,
            )  # (1, C, N_b, 1)
            feat[mask_b] = sampled_b.squeeze(0).squeeze(-1).transpose(0, 1)

        # 5. Zero out invalid features strictly
        feat = feat * valid.unsqueeze(-1).to(dtype=dtype)
        aux = {
            'depth': depth,
            'uv': uv,
            'raw_xyz': raw_xyz,
        }
        return feat, valid, aux
