"""Zero-init P3B modulation adapter."""

import torch
import torch.nn as nn

from .road_modulation_features_p3b import ROAD_FEATURE_DIM


class ZeroInitRoadModulation(nn.Module):
    """Map four road cues to per-channel affine modulation parameters."""

    def __init__(self, feature_dim=8, hidden_dim=16,
                 input_scale=(3.0, 0.364, 0.364, 1.0)):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.register_buffer(
            'input_scale', torch.as_tensor(input_scale, dtype=torch.float32))
        self.mlp = nn.Sequential(
            nn.Linear(ROAD_FEATURE_DIM, int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Linear(int(hidden_dim), self.feature_dim * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, features, road_prior):
        if features.shape[-1] != self.feature_dim:
            raise ValueError('expected %d base channels, got %d' % (
                self.feature_dim, features.shape[-1]))
        if road_prior.shape[-1] != ROAD_FEATURE_DIM:
            raise ValueError('expected four road-prior channels')
        normalized = road_prior / self.input_scale.to(
            dtype=road_prior.dtype, device=road_prior.device)
        gamma, beta = self.mlp(normalized).chunk(2, dim=-1)
        return features * (1.0 + gamma) + beta
