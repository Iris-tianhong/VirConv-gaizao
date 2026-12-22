"""Frozen completions computed only from measured proposal points."""
import hashlib

import torch

from .g2_pairs import MAX_OBS
from .surface import SurfaceBranch, local, score_loss


@torch.no_grad()
def crop_observations(points, rois):
    """Padded, evenly subsampled RoI clouds. No GT or supervision bank at inference."""
    crops, counts = [], []
    for b, boxes in enumerate(rois):
        scene = points[points[:, 0] == b, 1:4]
        size = boxes[:, 3:6]
        q = local(scene[None], boxes) / size[:, None].clamp_min(.01)
        inside = (q.abs() <= .60).all(-1) & (size > 0).all(-1)[:, None]
        total = inside.sum(1)
        count = total.clamp(max=MAX_OBS)
        obs = points.new_zeros(len(boxes), MAX_OBS, 3)
        if len(scene):
            # Rank within the crop rather than taking the first returns of a scan.
            pos = torch.arange(MAX_OBS, device=points.device)[None]
            ranks = (pos*total[:, None]) // count[:, None].clamp_min(1) + 1
            index = torch.searchsorted(inside.cumsum(1), ranks).clamp_max(len(scene)-1)
            obs = q.gather(1, index[..., None].expand(-1, -1, 3))
            obs.masked_fill_((pos >= count[:, None])[..., None], 0.)
        crops.append(obs)
        counts.append(count)
    return torch.cat(crops), torch.cat(counts)


class CompletionBranch(SurfaceBranch):
    def __init__(self, generator):
        super().__init__(generate=False)
        self.generator = generator.requires_grad_(False).eval()
        self.reset_stream(0)

    def reset_stream(self, seed):
        device = self.generator.anchors.device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.inputs = hashlib.sha256()
        self.batches = hashlib.sha256()

    def train(self, mode=True):
        super().train(mode)
        self.generator.eval()
        return self

    def forward(self, features, grid, rois, targets=None, points=None):
        if self.generator.anchors.device != points.device:
            raise RuntimeError('Generator and detector must use the same device')
        size = rois.reshape(-1, 7)[:, None, 3:6].clamp_min(.01)
        with torch.no_grad():
            obs, count = crop_observations(points, rois)
            if self.training:
                # Compare actual proposal and condition tensors, not just frame IDs.
                self.batches.update(points.detach().cpu().numpy().tobytes())
                for value in (rois, obs, count):
                    self.inputs.update(value.detach().cpu().numpy().tobytes())
            normalized = self.generator(obs, count, self.rng)
            xyz = normalized * size
        h = features + self.pos(grid / size)
        for layer in self.layers:
            h = layer(h)
        logits = self.score(h).squeeze(-1)
        prob = logits.sigmoid().unsqueeze(-1)
        encoded = self.point(torch.cat((h, normalized, prob), dim=-1))
        residual = self.fuse((encoded * prob).amax(1))
        residual = residual.masked_fill((count == 0)[:, None], 0.)
        if targets is not None:
            valid = (count > 0).reshape(rois.shape[:2])
            scored = dict(targets, reg_valid_mask=targets['reg_valid_mask'].bool() & valid,
                          gt_iou_of_rois=targets['gt_iou_of_rois'].masked_fill(~valid, .5))
            targets['score_loss'] = score_loss(xyz, logits, scored)
            targets['supported'] = int(((count > 0) & targets['reg_valid_mask'].flatten().bool()).sum())
            targets['residual_norm'] = residual.detach().norm(dim=-1).mean()
        return residual


def configure_detector(model, generator):
    model.eval().requires_grad_(False)
    head = model.roi_head
    head.requires_grad_(True)
    original = list(head.parameters())
    device = original[0].device
    head.surface = CompletionBranch(generator.to(device)).to(device)
    extra = [p for p in head.surface.parameters() if p.requires_grad]
    params = [dict(params=original, lr=1e-4), dict(params=extra, lr=1e-3)]
    for name, p in model.named_parameters():
        expected = name.startswith('roi_head.') and not name.startswith('roi_head.surface.generator.')
        if p.requires_grad != expected:
            raise RuntimeError('Incorrect freeze mask: '+name)
    return torch.optim.AdamW(params, weight_decay=.01)
