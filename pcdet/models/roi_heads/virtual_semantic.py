import torch
from torch.nn import functional as F

from ...utils.box_utils import boxes_to_corners_3d
from ...utils.virtual_semantic import PIXEL_STRIDE
from .road_geometry import RoIContextFusion


@torch.no_grad()
def original_training_corners(rois, aug, translation, seam, overlap):
    """Undo VirConv-T training transforms in reverse order."""
    corners = boxes_to_corners_3d(rois.reshape(-1, rois.shape[-1])[:, :7])
    corners = corners.reshape(*rois.shape[:2], 8, 3)
    x = corners[..., 0]
    boundary = seam[:, None, None]
    swapped = boundary.isfinite()
    right = rois[..., :1] >= boundary
    crosses = swapped & (x.amin(dim=-1, keepdim=True) <= boundary) & (
        x.amax(dim=-1, keepdim=True) >= boundary - overlap[:, None, None])
    shift = torch.where(right, -boundary, 70.4 - boundary)
    corners[..., 0] = x + torch.where(swapped, shift, 0)
    corners = (corners - translation[:, None, None, :]) / aug[:, None, None, 2:3]
    y = corners[..., 1] * (1 - 2 * aug[:, None, None, 1])
    x = corners[..., 0]
    cos = aug[:, None, None, 0].cos()
    sin = aug[:, None, None, 0].sin()
    raw = torch.stack((cos * x + sin * y, -sin * x + cos * y, corners[..., 2]), dim=-1)
    return raw, ~crosses.squeeze(-1)


@torch.no_grad()
def semantic_tokens(corners, roi_valid, projection, image_shape, integral):
    projected = torch.einsum('bnkj,bij->bnki', corners, projection[:, :, :3])
    projected += projection[:, None, None, :, 3]
    depth = projected[..., 2]
    uv = projected[..., :2] / depth.clamp_min(0.1)[..., None]
    lo, hi = uv.amin(dim=2), uv.amax(dim=2)
    size = hi - lo
    image_size = image_shape.flip(dims=(-1,))[:, None, :]
    visible = ((hi > 0) & (lo < image_size) & (size >= 1)).all(dim=-1)
    roi_valid = roi_valid & visible & (depth > 0.1).all(dim=-1) & torch.isfinite(uv).all(dim=-1).all(dim=-1)
    lo = torch.where(roi_valid[..., None], lo, 0)
    hi = torch.where(roi_valid[..., None], hi, 0)
    margin = ((hi - lo) * 0.25).clamp(min=4, max=48)
    edges = torch.stack((lo - margin, lo, (lo + hi) / 2, hi, hi + margin), dim=-1)
    grid_size = torch.div(image_size + PIXEL_STRIDE - 1, PIXEL_STRIDE, rounding_mode='floor')
    edges = (edges / PIXEL_STRIDE).clamp_min(0)
    edges = torch.cat((edges[..., :2].floor(), edges[..., 2:3].round(), edges[..., 3:].ceil()), dim=-1).long()
    edges = torch.minimum(edges, grid_size.long().unsqueeze(-1))
    xs, ys = edges.unbind(dim=2)
    x0, x1 = xs[..., :-1].unsqueeze(-2), xs[..., 1:].unsqueeze(-2)
    y0, y1 = ys[..., :-1].unsqueeze(-1), ys[..., 1:].unsqueeze(-1)
    batch = torch.arange(corners.shape[0], device=corners.device)[:, None, None, None]
    sums = integral[batch, y1, x1] - integral[batch, y0, x1] - integral[batch, y1, x0] + integral[batch, y0, x0]
    bad_box = (sums[..., 1:3, 1:3, -1] > 0).any(dim=-1).any(dim=-1)
    valid = (sums[..., 0] > 0) & (sums[..., -1] == 0) & (roi_valid & ~bad_box)[..., None, None]
    count = sums[..., :1].clamp_min(1)
    area = ((x1 - x0) * (y1 - y0) * PIXEL_STRIDE ** 2).clamp_min(1)
    density = (sums[..., 0] / area).clamp(0, 1)
    means = (sums[..., 1:-1] / count).clamp(0, 1)
    other = (1 - means[..., :2].sum(dim=-1, keepdim=True)).clamp_min(0)
    cell = torch.arange(4, device=corners.device, dtype=corners.dtype)
    x, y = torch.meshgrid(cell, cell, indexing='xy')
    position = (torch.stack((x, y), dim=-1) / 1.5 - 1).expand(*valid.shape, 2)
    tokens = torch.cat((position, means, other, density[..., None]), dim=-1)
    tokens = tokens.masked_fill(~valid[..., None], 0).flatten(0, 1).flatten(1, 2)
    support = sums[..., 0].masked_fill(~valid, 0).sum(dim=(-1, -2))
    valid = valid.flatten(0, 1).flatten(1, 2)
    quality = torch.stack((valid.float().mean(dim=1), (support.flatten() / 256).clamp_max(1),
                           tokens[..., 2:4].amax(dim=-1).sum(dim=1) / valid.sum(dim=1).clamp_min(1)), dim=1)
    return tokens, valid, quality


class VirtualSemanticFusion(RoIContextFusion):
    def __init__(self, channels):
        super().__init__(channels, token_channels=9)

    @staticmethod
    def integral_pixels(pixels):
        return F.pad(pixels.float().cumsum(dim=1).cumsum(dim=2), (0, 0, 1, 0, 1, 0))

    def forward(self, features, rois, roi_valid, batch_dict, integral, return_residual=False):
        with torch.no_grad():
            rois = rois.detach().float()
            if self.training:
                corners, away_from_seam = original_training_corners(
                    rois, batch_dict['aug_param'], batch_dict['semantic_translation'],
                    batch_dict['semantic_seam'], batch_dict['semantic_overlap'])
                roi_valid = roi_valid & away_from_seam
            else:
                corners = boxes_to_corners_3d(rois.reshape(-1, rois.shape[-1])[:, :7])
                corners = corners.reshape(*rois.shape[:2], 8, 3)
            tokens, valid, quality = semantic_tokens(corners, roi_valid, batch_dict['semantic_projection'],
                                                     batch_dict['semantic_image_shape'], integral)
        return self.fuse(features, tokens, valid, quality, return_residual=return_residual)
