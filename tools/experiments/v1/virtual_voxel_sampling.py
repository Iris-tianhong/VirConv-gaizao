"""Deterministic source-aware virtual occupied-voxel selection."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Dict, Iterable, Tuple

import numpy as np


DISTANCE_BIN_LABELS = ("0-15m", "15-30m", "30-45m", "45m+")


@dataclass(frozen=True)
class VoxelSelection:
    """Selected virtual points plus occupied-voxel statistics."""

    points: np.ndarray
    selected_keys: np.ndarray
    target_voxel_count: int
    selected_voxel_count: int
    candidate_voxel_count: int
    overlap_voxel_count: int
    distance_bin_counts: Dict[str, int]

    @property
    def shortfall(self) -> int:
        return self.target_voxel_count - self.selected_voxel_count


def input_voxel_keys(
    points: np.ndarray, point_cloud_range: np.ndarray, voxel_size: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Return xyz input-grid keys and a half-open in-range mask for every point."""
    points = np.asarray(points)
    point_cloud_range = np.asarray(point_cloud_range, dtype=np.float32)
    voxel_size = np.asarray(voxel_size, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("points must have shape (N, >=3)")
    if point_cloud_range.shape != (6,) or voxel_size.shape != (3,):
        raise ValueError("point_cloud_range must have 6 values and voxel_size 3 values")

    xyz = points[:, :3]
    lower, upper = point_cloud_range[:3], point_cloud_range[3:]
    valid = np.logical_and(xyz >= lower, xyz < upper).all(axis=1)
    keys = np.floor((xyz - lower) / voxel_size).astype(np.int64)
    return keys, valid


def occupied_keys(
    points: np.ndarray, point_cloud_range: np.ndarray, voxel_size: np.ndarray
) -> np.ndarray:
    """Return sorted unique occupied xyz keys for in-range points."""
    keys, valid = input_voxel_keys(points, point_cloud_range, voxel_size)
    if not valid.any():
        return np.empty((0, 3), dtype=np.int64)
    return np.unique(keys[valid], axis=0)


def _key_tuple(key: np.ndarray) -> Tuple[int, int, int]:
    return int(key[0]), int(key[1]), int(key[2])


def _stable_rng(seed: int, frame_id: str, namespace: str) -> np.random.Generator:
    token = f"{int(seed)}:{frame_id}:{namespace}".encode("utf-8")
    digest = hashlib.blake2b(token, digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def _group_indices(keys: np.ndarray, valid: np.ndarray) -> Dict[Tuple[int, int, int], np.ndarray]:
    groups: Dict[Tuple[int, int, int], list[int]] = {}
    for point_index in np.flatnonzero(valid):
        groups.setdefault(_key_tuple(keys[point_index]), []).append(int(point_index))
    return {key: np.asarray(indices, dtype=np.int64) for key, indices in groups.items()}


def _keys_array(keys: Iterable[Tuple[int, int, int]]) -> np.ndarray:
    materialized = list(keys)
    if not materialized:
        return np.empty((0, 3), dtype=np.int64)
    return np.asarray(materialized, dtype=np.int64)


def _distance_bin_counts(selected_keys: np.ndarray, point_cloud_range: np.ndarray, voxel_size: np.ndarray) -> Dict[str, int]:
    counts = {label: 0 for label in DISTANCE_BIN_LABELS}
    if selected_keys.size == 0:
        return counts
    centers = point_cloud_range[:3] + (selected_keys.astype(np.float32) + 0.5) * voxel_size
    distances = np.linalg.norm(centers[:, :2], axis=1)
    counts["0-15m"] = int((distances < 15).sum())
    counts["15-30m"] = int(((distances >= 15) & (distances < 30)).sum())
    counts["30-45m"] = int(((distances >= 30) & (distances < 45)).sum())
    counts["45m+"] = int((distances >= 45).sum())
    return counts


def summarize_selected_virtual_points(
    selected_points: np.ndarray,
    candidate_virtual_points: np.ndarray,
    lidar_points: np.ndarray,
    point_cloud_range: np.ndarray,
    voxel_size: np.ndarray,
    target_voxel_count: int,
) -> VoxelSelection:
    """Measure an already selected virtual-point subset on the input voxel grid."""
    selected_keys = occupied_keys(selected_points, point_cloud_range, voxel_size)
    candidate_keys = occupied_keys(candidate_virtual_points, point_cloud_range, voxel_size)
    lidar_keys = occupied_keys(lidar_points, point_cloud_range, voxel_size)
    selected_set = {_key_tuple(key) for key in selected_keys}
    lidar_set = {_key_tuple(key) for key in lidar_keys}
    return VoxelSelection(
        points=selected_points,
        selected_keys=selected_keys,
        target_voxel_count=int(target_voxel_count),
        selected_voxel_count=len(selected_set),
        candidate_voxel_count=len({_key_tuple(key) for key in candidate_keys}),
        overlap_voxel_count=len(selected_set & lidar_set),
        distance_bin_counts=_distance_bin_counts(selected_keys, point_cloud_range, voxel_size),
    )


def select_virtual_voxels(
    virtual_points: np.ndarray,
    lidar_points: np.ndarray,
    point_cloud_range: np.ndarray,
    voxel_size: np.ndarray,
    target_voxel_count: int,
    strategy: str,
    seed: int,
    frame_id: str,
) -> VoxelSelection:
    """Select whole virtual occupied voxels using Random or LiDAR complementarity."""
    if strategy not in {"random", "complementary"}:
        raise ValueError("strategy must be 'random' or 'complementary'")
    if target_voxel_count < 0:
        raise ValueError("target_voxel_count must be non-negative")

    virtual_keys, virtual_valid = input_voxel_keys(virtual_points, point_cloud_range, voxel_size)
    groups = _group_indices(virtual_keys, virtual_valid)
    candidate_keys = list(groups)
    selected_count = min(int(target_voxel_count), len(candidate_keys))
    rng = _stable_rng(seed, str(frame_id), strategy)

    if strategy == "random":
        selected_positions = rng.choice(len(candidate_keys), size=selected_count, replace=False) if selected_count else []
        selected_key_tuples = [candidate_keys[index] for index in selected_positions]
    else:
        lidar_keys, lidar_valid = input_voxel_keys(lidar_points, point_cloud_range, voxel_size)
        lidar_counts: Dict[Tuple[int, int, int], int] = {}
        for key in lidar_keys[lidar_valid]:
            key_tuple = _key_tuple(key)
            lidar_counts[key_tuple] = lidar_counts.get(key_tuple, 0) + 1
        tie_break = {key: value for key, value in zip(candidate_keys, rng.random(len(candidate_keys)))}
        selected_key_tuples = sorted(
            candidate_keys,
            key=lambda key: (-1.0 / (lidar_counts.get(key, 0) + 1), tie_break[key]),
        )[:selected_count]

    selected_indices = np.concatenate([groups[key] for key in selected_key_tuples]) if selected_key_tuples else np.empty(0, dtype=np.int64)
    selected_points = virtual_points[selected_indices]
    return summarize_selected_virtual_points(
        selected_points, virtual_points, lidar_points, point_cloud_range, voxel_size, target_voxel_count
    )
