"""Sparse sampling and a rejectable residual on a frozen VirConv-T output."""

import math

import torch
from torch import nn

from .geometry import GRID_SIZE, MAX_SHIFT_M


def sample_voxels(sparse, xyz, voxel_size, point_range, stride):
    """Trilinearly sample occupied sparse voxels for one frame, with an explicit mask."""
    features, indices = sparse.features, sparse.indices
    shape = xyz.shape[:-1]
    query = xyz.reshape(-1, 3)
    if len(indices) == 0 or len(query) == 0:
        return features.new_zeros((*shape, features.shape[-1])), xyz.new_zeros(shape, dtype=torch.bool)

    bounds = xyz.new_tensor(point_range)
    size = xyz.new_tensor(voxel_size) * stride
    position = (query - bounds[:3]) / size - 0.5
    low = position.floor()
    fraction = position - low
    corners = indices.new_tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    neighbors = low.long()[:, None, :] + corners
    shape_xyz = indices.new_tensor(list(sparse.spatial_shape)[::-1])
    inside = ((query >= bounds[:3]) & (query < bounds[3:])).all(dim=-1)
    inside = inside[:, None] & ((neighbors >= 0) & (neighbors < shape_xyz)).all(dim=-1)
    width, height = sparse.spatial_shape[2], sparse.spatial_shape[1]
    keys = (indices[:, 1].long() * height + indices[:, 2]) * width + indices[:, 3]
    keys, order = keys.sort()
    requested = (neighbors[..., 2] * height + neighbors[..., 1]) * width + neighbors[..., 0]
    locations = torch.searchsorted(keys, requested).clamp(max=len(keys) - 1)
    present = inside & (keys[locations] == requested)
    weights = torch.where(corners.bool(), fraction[:, None, :], 1 - fraction[:, None, :]).prod(dim=-1)
    weights = weights * present
    mass = weights.sum(dim=-1)
    values = (features[order[locations]] * weights[..., None]).sum(dim=1)
    values = values / mass[:, None].clamp(min=1e-6)
    return values.reshape(*shape, features.shape[-1]), (mass > 0).reshape(shape)


class RayResidualHead(nn.Module):
    def __init__(self, lidar_channels, virtual_channels, hidden=64):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(lidar_channels + 4, hidden), nn.ReLU())
        self.key = nn.Sequential(nn.Linear(virtual_channels + 2, hidden), nn.ReLU())
        self.value = nn.Linear(virtual_channels, hidden)
        self.no_match = nn.Linear(hidden, 1)
        self.residual = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.scale = math.sqrt(hidden)

    def forward(self, lidar, query_info, supported, virtual, relation, present):
        query = self.query(torch.cat((lidar.float(), query_info), dim=-1))
        virtual = virtual.float()
        keys = self.key(torch.cat((virtual, relation), dim=-1))
        score = (query.unsqueeze(-2) * keys).sum(dim=-1) / self.scale
        score = score.masked_fill(~(supported.unsqueeze(-1) & present), float('-inf'))
        weights = torch.cat((score, self.no_match(query)), dim=-1).softmax(dim=-1)[..., :-1]
        mass = weights.sum(dim=(-1, -2))
        count = supported.sum(dim=-1).clamp(min=1)
        lidar_context = (query * supported.unsqueeze(-1)).sum(dim=1) / count[:, None]
        retrieved = (self.value(virtual) * weights.unsqueeze(-1)).sum(dim=(1, 2))
        retrieved = retrieved / mass.clamp(min=1e-6)[:, None]
        delta = self.residual(torch.cat((lidar_context, retrieved), dim=-1)).squeeze(-1)
        return MAX_SHIFT_M * delta.tanh() * (mass / count)


class GridRayResidualHead(RayResidualHead):
    """Match within each query, then fuse the ordered RoI grid jointly."""

    def __init__(self, lidar_channels, virtual_channels, hidden=64):
        super().__init__(lidar_channels, virtual_channels, hidden)
        self.grid_points = GRID_SIZE ** 3
        self.grid_fusion = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU())
        self.residual = nn.Sequential(nn.Linear(self.grid_points * hidden, hidden),
                                      nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, lidar, query_info, supported, virtual, relation, present):
        if lidar.shape[1] != self.grid_points:
            raise ValueError('Grid fusion expects {} ordered RoI queries'.format(self.grid_points))
        query = self.query(torch.cat((lidar.float(), query_info), dim=-1))
        virtual = virtual.float()
        keys = self.key(torch.cat((virtual, relation), dim=-1))
        available = supported.unsqueeze(-1) & present
        score = (query.unsqueeze(-2) * keys).sum(dim=-1) / self.scale
        score = score.masked_fill(~available, float('-inf'))
        weights = torch.cat((score, self.no_match(query)), dim=-1).softmax(dim=-1)[..., :-1]
        acceptance = weights.sum(dim=-1)
        retrieved = (self.value(virtual) * weights.unsqueeze(-1)).sum(dim=-2)
        retrieved = retrieved / acceptance.clamp(min=1e-6).unsqueeze(-1)
        fused = self.grid_fusion(torch.cat((query, retrieved), dim=-1))
        fused = fused * acceptance.unsqueeze(-1)
        # Flatten in cache x/y/z order so opposite sides retain distinct inputs.
        delta = self.residual(fused.reshape(len(fused), -1)).squeeze(-1)
        count = supported.sum(dim=-1).clamp(min=1)
        return MAX_SHIFT_M * delta.tanh() * (acceptance.sum(dim=-1) / count)


HEADS = {'global': RayResidualHead, 'grid': GridRayResidualHead}
