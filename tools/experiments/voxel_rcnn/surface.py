"""RoI-local surface branch. Inputs and outputs use LiDAR metres."""
import torch
from torch import nn
from torch.nn import functional as F


def rotate(xyz, angle):
    c, s = angle.cos()[:, None], angle.sin()[:, None]
    x, y, z = xyz.unbind(-1)
    return torch.stack((x*c - y*s, x*s + y*c, z), dim=-1)


def local(xyz, boxes):
    return rotate(xyz - boxes[:, None, :3], -boxes[:, 6])


def world(xyz, boxes):
    return rotate(xyz, boxes[:, 6]) + boxes[:, None, :3]


@torch.no_grad()
def mirror_targets(points, gt, rois, cap=128):
    """Take at most cap shuffled returns per GT. Mirror in GT, then move into RoI."""
    xyz = local(points[None, :, :3], gt)
    inside = (xyz.abs() <= gt[:, None, 3:6] * .5).all(-1)
    if points.shape[0] == 0:
        return xyz, inside
    # Keep real indices in input order and move invalid positions to the end.
    order = torch.arange(points.shape[0], device=points.device).expand_as(inside)
    ids = order.masked_fill(~inside, points.shape[0]).topk(
        min(cap, points.shape[0]), largest=False, sorted=True).indices
    mask = inside.gather(1, ids)
    real = xyz.gather(1, ids[..., None].expand(-1, -1, 3))
    both = torch.cat([real, real * real.new_tensor([1., -1., 1.])], dim=1)
    return local(world(both, gt), rois), mask.repeat(1, 2)


def shape_loss(pred, targets, points):
    """Symmetric unsquared Chamfer over positive RoIs with measured support."""
    distances = []
    for b, pos in enumerate(targets['reg_valid_mask'].bool()):
        if not pos.any():
            continue
        roi = targets['rois'][b, pos, :7]
        gt = targets['gt_of_rois_src'][b, pos, :7]
        target, mask = mirror_targets(points[points[:, 0] == b, 1:4], gt, roi)
        keep = mask.any(1)
        if not keep.any():
            continue
        mask = mask[keep]
        d = torch.cdist(pred[b, pos][keep], target[keep])
        forward = d.masked_fill(~mask[:, None], float('inf')).amin(2).mean(1)
        backward = (d.amin(1) * mask).sum(1) / mask.sum(1)
        distances.append(.5 * (forward + backward))
    if not distances:
        return pred.sum() * 0, 0
    values = torch.cat(distances)
    return values.mean(), values.numel()


def score_loss(xyz, logits, targets):
    # Only confident background RoIs get all-zero labels. Ignore ambiguous RoIs.
    pos = targets['reg_valid_mask'].reshape(-1).bool()
    bg = targets['gt_iou_of_rois'].reshape(-1) < .25
    roi = targets['rois'].reshape(-1, 7)
    gt = targets['gt_of_rois_src'].reshape(-1, 8)
    rel = local(world(xyz.detach(), roi), gt)
    fg = (rel.abs() <= gt[:, None, 3:6] * .5).all(-1) & pos[:, None]
    raw = F.binary_cross_entropy_with_logits(logits, fg.float(), reduction='none').mean(1)
    # Avoid the large number of easy background proposals dominating point scores.
    parts = [raw[m].mean() for m in (pos, bg) if m.any()]
    return torch.stack(parts).mean() if parts else logits.sum() * 0


class SurfaceBranch(nn.Module):
    def __init__(self, generate):
        super().__init__()
        self.pos = nn.Linear(3, 96)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(96, 4, 192, dropout=0., batch_first=True)
            for _ in range(2)])
        self.score = nn.Linear(96, 1)
        self.point = nn.Sequential(nn.Linear(100, 128), nn.ReLU(), nn.Linear(128, 256), nn.ReLU())
        self.fuse = nn.Linear(256, 256, bias=False)
        nn.init.zeros_(self.fuse.weight)
        self.offset = None
        if generate:
            self.offset = nn.Sequential(nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 3))
            nn.init.normal_(self.offset[-1].weight, std=.001)
            nn.init.zeros_(self.offset[-1].bias)

    def forward(self, features, grid, rois, targets=None, points=None):
        size = rois.reshape(-1, 7)[:, None, 3:6].clamp_min(.01)
        h = features + self.pos(grid / size)
        for layer in self.layers:
            h = layer(h)
        xyz = grid if self.offset is None else grid + .5 * size * self.offset(h).tanh()
        logits = self.score(h).squeeze(-1)
        prob = logits.sigmoid().unsqueeze(-1)
        encoded = self.point(torch.cat((h, xyz / size, prob), dim=-1))
        residual = self.fuse((encoded * prob).amax(1))
        if targets is not None:
            targets['score_loss'] = score_loss(xyz, logits, targets)
            if self.offset is not None:
                pred = xyz.reshape(*rois.shape[:2], grid.shape[1], 3)
                targets['surface_loss'], targets['supported'] = shape_loss(pred, targets, points)
                targets['offset_m'] = (xyz - grid).detach().norm(dim=-1).mean()
            targets['residual_norm'] = residual.detach().norm(dim=-1).mean()
        return residual
