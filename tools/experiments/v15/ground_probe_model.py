"""Identical architecture for vehicle-only and ground-conditioned probes."""
import torch
from torch import nn


class ZProbe(nn.Module):
    def __init__(self, feature_dim, width=64, limit=.3):
        super().__init__()
        self.limit = limit
        self.query = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, width), nn.ReLU())
        self.box = nn.Linear(8, width)
        self.key = nn.Sequential(nn.Linear(4, width), nn.ReLU(), nn.Linear(width, width))
        self.value = nn.Sequential(nn.Linear(4, width), nn.ReLU(), nn.Linear(width, width))
        self.output = nn.Sequential(nn.Linear(width*2, width), nn.ReLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, features, boxes, tokens, mask, use_ground=True):
        # Identical support gating for both controls; invalid neighborhoods => exact fallback.
        valid = mask.sum(1) >= 3
        b = torch.stack((boxes[:, 0]/70.4, boxes[:, 1]/40, boxes[:, 2]/3,
                         boxes[:, 3]/5, boxes[:, 4]/2, boxes[:, 5]/2,
                         torch.sin(boxes[:, 6]), torch.cos(boxes[:, 6])), dim=1)
        query = self.query(features) + self.box(b)
        if not use_ground:
            tokens = torch.zeros_like(tokens)
        logits = (self.key(tokens)*query[:, None]).sum(-1) / query.shape[-1]**.5
        logits = logits.masked_fill(~mask, -1e4)
        weights = torch.softmax(logits, dim=1)*mask.to(logits.dtype)
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)
        context = (weights[..., None]*self.value(tokens)).sum(1)
        delta = self.limit*torch.tanh(self.output(torch.cat((query, context), dim=1))[:, 0])
        return delta*valid.to(delta.dtype)
