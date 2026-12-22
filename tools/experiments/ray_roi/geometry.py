"""Camera-ray queries and support from measured LiDAR in sensor coordinates."""

import numpy as np


OFFSETS_M = (0.0, 0.75, 1.5, 3.0, 6.0)
GRID_SIZE = 2
SUPPORT_RADIUS_M = 0.8
MAX_SHIFT_M = 1.0
FAR_M = 40.0


def unit_vector(points):
    magnitude = np.linalg.norm(points, axis=-1, keepdims=True)
    return points / np.maximum(magnitude, 1e-6)


def rotate_xy(points, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    x, y, z = np.moveaxis(points, -1, 0)
    x_rotated, y_rotated = c * x - s * y, s * x + c * y
    return np.stack((x_rotated, y_rotated, np.broadcast_to(z, x_rotated.shape)), axis=-1)


def roi_queries(boxes, points, valid):
    """Return fixed grid positions and distance to the nearest measured return."""
    axis = (np.arange(GRID_SIZE, dtype=np.float32) + 0.5) / GRID_SIZE - 0.5
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1).reshape(-1, 3)
    xyz = boxes[:, None, :3] + rotate_xy(grid * boxes[:, None, 3:6], boxes[:, None, 6])
    distance = np.full(xyz.shape[:2], np.inf, dtype=np.float32)
    ordered = points[np.argsort(points[:, 0])]
    for i in np.flatnonzero(valid):
        query = xyz[i]
        lower, upper = query.min(axis=0) - SUPPORT_RADIUS_M, query.max(axis=0) + SUPPORT_RADIUS_M
        start = np.searchsorted(ordered[:, 0], lower[0])
        stop = np.searchsorted(ordered[:, 0], upper[0], side='right')
        nearby = ordered[start:stop]
        nearby = nearby[((nearby[:, 1:] >= lower[1:]) & (nearby[:, 1:] <= upper[1:])).all(axis=1)]
        if len(nearby):
            squared = ((query[:, None] - nearby) ** 2).sum(axis=-1)
            distance[i] = np.sqrt(squared.min(axis=1))
    return xyz.astype(np.float32), grid, distance


def search_positions(queries, boxes, camera, mode):
    """Use equal distances for both arms, changing only the directions."""
    ray = unit_vector(queries - camera)
    distances = np.asarray(OFFSETS_M, dtype=np.float32)
    if mode == 'ray':
        directions = ray[:, :, None, :]
    elif mode == 'local':
        # Equal heights prevent far control taps from disproportionately leaving the voxel grid.
        axes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], dtype=np.float32)
        local = rotate_xy(axes[None, None, :, :], boxes[:, None, None, 6])
        horizontal = local[..., :2] * np.linalg.norm(ray[..., :2], axis=-1)[:, :, None, None]
        vertical = np.broadcast_to(ray[:, :, None, 2:3], (*horizontal.shape[:-1], 1))
        directions = np.concatenate((horizontal, vertical), axis=-1)
    else:
        raise ValueError('Unknown candidate sampling mode: ' + mode)
    offsets = directions * distances[None, None, :, None]
    axial = (offsets * ray[:, :, None, :]).sum(axis=-1)
    lateral = np.linalg.norm(offsets - axial[..., None] * ray[:, :, None, :], axis=-1)
    relation = np.stack((axial, lateral), axis=-1) / distances[-1]
    return (queries[:, :, None, :] + offsets).astype(np.float32), relation.astype(np.float32)
