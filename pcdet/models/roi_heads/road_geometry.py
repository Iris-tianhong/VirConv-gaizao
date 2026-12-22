import torch
from torch import nn


@torch.no_grad()
def road_tokens(rois, roi_valid, road_points, seam, margin, height_limit):
    """Collect up to four real road points per quadrant of each rotated RoI."""
    tokens = rois.new_zeros((*rois.shape[:2], 4, 4, 4))
    valid = tokens.new_zeros(tokens.shape[:-1], dtype=torch.bool)
    for batch_index, boxes in enumerate(rois):
        points = road_points[road_points[:, 0] == batch_index, 1:].to(rois.dtype)
        if points.shape[0] == 0:
            continue
        count = min(4, points.shape[0])
        for start in range(0, boxes.shape[0], 32):
            box = boxes[start:start + 32]
            dx = points[None, :, 0] - box[:, None, 0]
            dy = points[None, :, 1] - box[:, None, 1]
            cos, sin = box[:, 6:7].cos(), box[:, 6:7].sin()
            x = cos * dx + sin * dy
            y = -sin * dx + cos * dy
            z = points[None, :, 2] - (box[:, 2:3] - box[:, 5:6] / 2)
            half_x, half_y = box[:, 3:4] / 2, box[:, 4:5] / 2
            # A scene swap joins two unrelated parts of the frame at this X.
            x_extent = cos.abs() * (half_x + margin) + sin.abs() * (half_y + margin)
            box_valid = roi_valid[batch_index, start:start + len(box), None]
            box_valid = box_valid & ((box[:, :1] - seam[batch_index]).abs() > x_extent)
            inside = (x.abs() <= half_x + margin) & (y.abs() <= half_y + margin)
            outside = (x.abs() > half_x + 0.2) | (y.abs() > half_y + 0.2)
            usable = box_valid & inside & outside & (z.abs() <= height_limit)
            quadrant = 2 * (x >= 0).long() + (y >= 0).long()
            distance = x.square() + y.square()
            for sector in range(4):
                rank = distance.masked_fill(~(usable & (quadrant == sector)), float('inf'))
                cost, indices = rank.topk(count, dim=1, largest=False)
                found = torch.isfinite(cost)
                values = torch.stack((x.gather(1, indices) / 10, y.gather(1, indices) / 10,
                                      z.gather(1, indices), points[indices, 3]), dim=-1)
                tokens[batch_index, start:start + len(box), sector, :count] = values.masked_fill(
                    ~found[..., None], 0)
                valid[batch_index, start:start + len(box), sector, :count] = found
    return tokens.flatten(0, 1), valid.flatten(0, 1)


class RoIContextFusion(nn.Module):
    def __init__(self, channels, token_channels):
        super().__init__()
        self.num_heads = 4
        self.head_dim = 32
        hidden = self.num_heads * self.head_dim
        self.encode = nn.Sequential(nn.Linear(token_channels, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        # The OneCycle optimizer collects parameters from leaf modules.
        self.query = nn.Linear(channels, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.gate = nn.Sequential(nn.Linear(hidden + 3, 32), nn.ReLU(), nn.Linear(32, 1))
        self.residual = nn.Linear(hidden, channels, bias=False)
        nn.init.zeros_(self.residual.weight)

    def fuse(self, object_features, tokens, valid, quality, return_residual=False):
        supported = valid.any(dim=1)
        encoded = self.encode(tokens.to(object_features.dtype))
        query = self.query(object_features)
        q = query.reshape(-1, self.num_heads, 1, self.head_dim)
        k = self.key(encoded).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
        v = self.value(encoded).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
        logits = (q @ k.transpose(-2, -1)) * self.head_dim ** -0.5
        # Give empty rows one finite softmax entry, then discard their residual.
        valid = valid.clone()
        valid[:, 0] |= ~supported
        weights = logits.masked_fill(~valid[:, None, None, :], float('-inf')).softmax(dim=-1)
        context = (weights @ v).flatten(1)
        gate = self.gate(torch.cat((query, quality.to(query.dtype)), dim=1)).sigmoid()
        residual = gate * self.residual(context)
        if return_residual:
            return torch.where(supported[:, None], residual, torch.zeros_like(residual))
        enhanced = object_features + residual
        return torch.where(supported[:, None], enhanced, object_features)


class RoadGeometryFusion(RoIContextFusion):
    def __init__(self, channels, config):
        super().__init__(channels, token_channels=4)
        self.margin = config.get('MARGIN', 4.0)
        self.height_limit = config.get('HEIGHT_LIMIT', 1.5)

    def forward(self, object_features, rois, roi_valid, road_points, seam, return_residual=False):
        tokens, valid = road_tokens(rois.detach(), roi_valid, road_points, seam,
                                    self.margin, self.height_limit)
        coverage = valid.any(dim=-1).float().mean(dim=-1)
        tokens = tokens.flatten(1, 2).to(object_features.dtype)
        valid = valid.flatten(1, 2)
        count = valid.sum(dim=1)
        quality = torch.stack((count / valid.shape[1], coverage,
                               tokens[:, :, 3].sum(dim=1) / count.clamp_min(1)), dim=1)
        return self.fuse(object_features, tokens, valid, quality, return_residual=return_residual)
