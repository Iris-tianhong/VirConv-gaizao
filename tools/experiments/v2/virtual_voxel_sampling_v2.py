"""Distance-stratified virtual occupied-voxel selection for experiment V2."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Dict, Tuple

import numpy as np

from .virtual_voxel_sampling import (
    VoxelSelection,
    input_voxel_keys,
    occupied_keys,
    summarize_selected_virtual_points,
)


STRATA = ("0-15m", "15-30m", "30-45m", "45m+")


@dataclass(frozen=True)
class StratifiedSelection:
    """Whole-voxel selection plus statistics for every radial distance stratum."""

    summary: VoxelSelection
    candidate_by_stratum: Dict[str, int]
    target_by_stratum: Dict[str, int]
    selected_by_stratum: Dict[str, int]
    shortfall_by_stratum: Dict[str, int]
    overlap_by_stratum: Dict[str, int]

    @property
    def points(self) -> np.ndarray:
        return self.summary.points

    @property
    def selected_keys(self) -> np.ndarray:
        return self.summary.selected_keys


def stratum_for_keys(
    keys: np.ndarray, point_cloud_range: np.ndarray, voxel_size: np.ndarray
) -> np.ndarray:
    """Assign each input-grid key to one radial voxel-center distance stratum."""
    keys = np.asarray(keys, dtype=np.int64)
    if keys.ndim != 2 or keys.shape[1] != 3:
        raise ValueError("keys must have shape (N, 3)")
    point_cloud_range = np.asarray(point_cloud_range, dtype=np.float32)
    voxel_size = np.asarray(voxel_size, dtype=np.float32)
    centers = point_cloud_range[:3] + (keys.astype(np.float32) + 0.5) * voxel_size
    radial_distance = np.linalg.norm(centers[:, :2], axis=1)
    return np.select(
        [radial_distance < 15.0, radial_distance < 30.0, radial_distance < 45.0],
        ["0-15m", "15-30m", "30-45m"],
        default="45m+",
    )


def stvd_stratum_budgets(
    stvd_points: np.ndarray, point_cloud_range: np.ndarray, voxel_size: np.ndarray
) -> Dict[str, int]:
    """Count original StVD occupied virtual voxels in each stratum."""
    keys = occupied_keys(stvd_points, point_cloud_range, voxel_size)
    labels = stratum_for_keys(keys, point_cloud_range, voxel_size)
    return {stratum: int((labels == stratum).sum()) for stratum in STRATA}


def summarize_stratified_selection(
    selected_points: np.ndarray,
    candidate_virtual_points: np.ndarray,
    lidar_points: np.ndarray,
    point_cloud_range: np.ndarray,
    voxel_size: np.ndarray,
    budgets: Dict[str, int],
) -> StratifiedSelection:
    """Calculate four-stratum statistics for any already-selected virtual points."""
    if set(budgets) != set(STRATA):
        raise ValueError(f"budgets must contain exactly {STRATA}")
    candidate_keys = occupied_keys(candidate_virtual_points, point_cloud_range, voxel_size)
    selected_keys = occupied_keys(selected_points, point_cloud_range, voxel_size)
    lidar_keys = occupied_keys(lidar_points, point_cloud_range, voxel_size)
    candidate_labels = stratum_for_keys(candidate_keys, point_cloud_range, voxel_size)
    selected_labels = stratum_for_keys(selected_keys, point_cloud_range, voxel_size)
    lidar_key_set = {tuple(int(value) for value in key) for key in lidar_keys}
    candidate_by_stratum = {stratum: int((candidate_labels == stratum).sum()) for stratum in STRATA}
    selected_by_stratum = {stratum: int((selected_labels == stratum).sum()) for stratum in STRATA}
    target_by_stratum = {stratum: int(budgets[stratum]) for stratum in STRATA}
    shortfall_by_stratum = {
        stratum: target_by_stratum[stratum] - selected_by_stratum[stratum] for stratum in STRATA
    }
    overlap_by_stratum = {
        stratum: sum(
            tuple(int(value) for value in key) in lidar_key_set
            for key in selected_keys[selected_labels == stratum]
        )
        for stratum in STRATA
    }
    summary = summarize_selected_virtual_points(
        selected_points, candidate_virtual_points, lidar_points,
        point_cloud_range, voxel_size, sum(target_by_stratum.values()),
    )
    return StratifiedSelection(
        summary=summary,
        candidate_by_stratum=candidate_by_stratum,
        target_by_stratum=target_by_stratum,
        selected_by_stratum=selected_by_stratum,
        shortfall_by_stratum=shortfall_by_stratum,
        overlap_by_stratum=overlap_by_stratum,
    )


def _seeded_rng(seed: int, frame_id: str, branch_id: int, stratum: str, namespace: str) -> np.random.Generator:
    token = f"{int(seed)}:{frame_id}:{int(branch_id)}:{stratum}:{namespace}".encode("utf-8")
    digest = hashlib.blake2b(token, digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def _group_candidate_indices(
    virtual_points: np.ndarray, point_cloud_range: np.ndarray, voxel_size: np.ndarray
) -> Tuple[Dict[Tuple[int, int, int], np.ndarray], Dict[Tuple[int, int, int], str]]:
    keys, valid = input_voxel_keys(virtual_points, point_cloud_range, voxel_size)
    groups: Dict[Tuple[int, int, int], list[int]] = {}
    for index in np.flatnonzero(valid):
        key = tuple(int(value) for value in keys[index])
        groups.setdefault(key, []).append(int(index))
    finalized_groups = {key: np.asarray(indices, dtype=np.int64) for key, indices in groups.items()}
    unique_keys = np.asarray(list(finalized_groups), dtype=np.int64) if finalized_groups else np.empty((0, 3), dtype=np.int64)
    labels = stratum_for_keys(unique_keys, point_cloud_range, voxel_size)
    key_to_stratum = {tuple(int(value) for value in key): str(label) for key, label in zip(unique_keys, labels)}
    return finalized_groups, key_to_stratum


def select_stratified_virtual_voxels(
    virtual_points: np.ndarray,
    lidar_points: np.ndarray,
    point_cloud_range: np.ndarray,
    voxel_size: np.ndarray,
    budgets: Dict[str, int],
    strategy: str,
    seed: int,
    frame_id: str,
    branch_id: int,
) -> StratifiedSelection:
    """Select full virtual voxels under an exact StVD-derived four-stratum budget."""
    if strategy not in {"random_stratified", "complementary_stratified"}:
        raise ValueError("strategy must be random_stratified or complementary_stratified")
    missing = set(STRATA) - set(budgets)
    unexpected = set(budgets) - set(STRATA)
    if missing or unexpected:
        raise ValueError(f"budgets must contain exactly {STRATA}; missing={missing}, unexpected={unexpected}")
    if any(int(budgets[stratum]) < 0 for stratum in STRATA):
        raise ValueError("all stratum budgets must be non-negative")

    groups, key_to_stratum = _group_candidate_indices(virtual_points, point_cloud_range, voxel_size)
    candidate_keys = {stratum: [] for stratum in STRATA}
    for key, stratum in key_to_stratum.items():
        candidate_keys[stratum].append(key)

    lidar_keys, lidar_valid = input_voxel_keys(lidar_points, point_cloud_range, voxel_size)
    lidar_counts: Dict[Tuple[int, int, int], int] = {}
    for key in lidar_keys[lidar_valid]:
        key_tuple = tuple(int(value) for value in key)
        lidar_counts[key_tuple] = lidar_counts.get(key_tuple, 0) + 1
    lidar_key_set = set(lidar_counts)

    selected_key_tuples = []
    candidate_by_stratum: Dict[str, int] = {}
    target_by_stratum: Dict[str, int] = {}
    selected_by_stratum: Dict[str, int] = {}
    shortfall_by_stratum: Dict[str, int] = {}
    overlap_by_stratum: Dict[str, int] = {}
    for stratum in STRATA:
        candidates = candidate_keys[stratum]
        target = int(budgets[stratum])
        candidate_by_stratum[stratum] = len(candidates)
        target_by_stratum[stratum] = target
        select_count = min(target, len(candidates))
        rng = _seeded_rng(seed, str(frame_id), branch_id, stratum, strategy)
        if strategy == "random_stratified":
            positions = rng.choice(len(candidates), size=select_count, replace=False) if select_count else []
            selected = [candidates[index] for index in positions]
        else:
            ties = {key: value for key, value in zip(candidates, rng.random(len(candidates)))}
            selected = sorted(
                candidates,
                key=lambda key: (-1.0 / (lidar_counts.get(key, 0) + 1), ties[key]),
            )[:select_count]
        selected_key_tuples.extend(selected)
        selected_by_stratum[stratum] = len(selected)
        shortfall_by_stratum[stratum] = target - len(selected)
        overlap_by_stratum[stratum] = sum(key in lidar_key_set for key in selected)

    selected_indices = (
        np.concatenate([groups[key] for key in selected_key_tuples])
        if selected_key_tuples else np.empty(0, dtype=np.int64)
    )
    return summarize_stratified_selection(
        virtual_points[selected_indices], virtual_points, lidar_points,
        point_cloud_range, voxel_size, target_by_stratum,
    )
