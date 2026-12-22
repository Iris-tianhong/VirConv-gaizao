"""Shared inverse global augmentation utilities (NumPy and PyTorch)."""
import numpy as np
import torch


def _rotate_z_numpy(xyz, angle):
    """Match pcdet.utils.common_utils.rotate_points_along_z on (..., 3) arrays."""
    orig_shape = xyz.shape
    pts = xyz.reshape(-1, 3)
    c = np.cos(angle)
    s = np.sin(angle)
    x = pts[:, 0] * c - pts[:, 1] * s
    y = pts[:, 0] * s + pts[:, 1] * c
    out = np.stack([x, y, pts[:, 2]], axis=-1)
    return out.reshape(orig_shape).astype(xyz.dtype, copy=False)


def _rotate_z_torch(xyz, angle):
    """Match pcdet.utils.common_utils.rotate_points_along_z on (N, 3) tensors with per-point or scalar angle."""
    c = torch.cos(angle)
    s = torch.sin(angle)
    x = xyz[..., 0] * c - xyz[..., 1] * s
    y = xyz[..., 0] * s + xyz[..., 1] * c
    return torch.stack([x, y, xyz[..., 2]], dim=-1)


def invert_lidar_aug_numpy(xyz, aug_param=None, translation=None, flip_first=None):
    """
    Undo global LiDAR augmentations in exact reverse order.

    Supported aug_param formats:
      - (3,): [angle, flip_x, scale] (default order: rotation -> flip_x -> scaling -> translation,
              matching data_augmentor.py lines 189-198: subtract translation -> divide scale -> flip_x -> rotate(-angle)).
      - (4,): [angle, flip_x, scale, flip_first] (when flip_first == 1, forward order was
              flip_x -> rotation -> scaling -> translation, so inverse is:
              subtract translation -> divide scale -> rotate(-angle) -> flip_x).
    """
    pts = np.array(xyz, dtype=np.float32, copy=True)
    if translation is not None:
        pts = pts - np.asarray(translation, dtype=np.float32)

    if aug_param is None:
        return pts

    aug = np.asarray(aug_param, dtype=np.float32).reshape(-1)
    angle = float(aug[0])
    flip_x = bool(round(float(aug[1])))
    scale = float(aug[2])
    if flip_first is None:
        is_flip_first = bool(round(float(aug[3]))) if aug.size >= 4 else False
    else:
        is_flip_first = bool(flip_first)

    pts = pts / scale
    if is_flip_first:
        pts = _rotate_z_numpy(pts, -angle)
        if flip_x:
            pts[..., 1] *= -1.0
    else:
        if flip_x:
            pts[..., 1] *= -1.0
        pts = _rotate_z_numpy(pts, -angle)
    return pts


def invert_lidar_aug_torch(xyz, batch_idx, aug_param=None, translation=None, flip_first=None):
    """
    PyTorch batched counterpart of invert_lidar_aug_numpy, numerically identical.

    Args:
        xyz: (N, 3) float tensor in augmented LiDAR frame.
        batch_idx: (N,) long tensor of batch indices in [0, B).
        aug_param: optional (B, 3) or (B, 4) float tensor [angle, flip_x, scale[, flip_first]].
        translation: optional (B, 3) float tensor.
        flip_first: optional bool override.
    Returns:
        raw_xyz: (N, 3) float tensor in original pre-augmentation LiDAR frame.
    """
    pts = xyz.clone()
    if pts.numel() == 0:
        return pts

    b_idx = batch_idx.long()
    if translation is not None:
        pts = pts - translation[b_idx].to(dtype=pts.dtype)

    if aug_param is None:
        return pts

    cur_aug = aug_param[b_idx].to(dtype=pts.dtype)
    angle = cur_aug[:, 0]
    flip_sign = 1.0 - 2.0 * (cur_aug[:, 1] > 0.5).to(dtype=pts.dtype)
    scale = cur_aug[:, 2]

    if flip_first is not None:
        ff_mask = torch.full((pts.shape[0],), bool(flip_first), dtype=torch.bool, device=pts.device)
    elif cur_aug.shape[-1] >= 4:
        ff_mask = cur_aug[:, 3] > 0.5
    else:
        ff_mask = torch.zeros((pts.shape[0],), dtype=torch.bool, device=pts.device)

    pts = pts / scale.unsqueeze(-1)

    pts_rot_first = pts.clone()
    pts_rot_first[:, 1] = pts_rot_first[:, 1] * flip_sign
    pts_rot_first = _rotate_z_torch(pts_rot_first, -angle)

    if not torch.any(ff_mask):
        return pts_rot_first

    pts_flip_first = _rotate_z_torch(pts, -angle)
    pts_flip_first[:, 1] = pts_flip_first[:, 1] * flip_sign

    if torch.all(ff_mask):
        return pts_flip_first

    return torch.where(ff_mask.unsqueeze(-1), pts_flip_first, pts_rot_first)
