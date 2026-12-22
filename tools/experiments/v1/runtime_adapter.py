"""Process-local adapter that injects virtual-voxel sampling into evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

import numpy as np

from .virtual_voxel_sampling import (
    VoxelSelection,
    occupied_keys,
    select_virtual_voxels,
    summarize_selected_virtual_points,
)


class VirtualVoxelExperimentAdapter:
    """Temporarily replace VirConv's virtual-point discard in one Python process."""

    def __init__(
        self,
        strategy: str,
        budget_mode: str,
        budget_ratio: float,
        seed: int,
        output_dir: Path,
        dataset_template_cls: Optional[Type[Any]] = None,
    ) -> None:
        if strategy not in {"stvd", "random", "complementary"}:
            raise ValueError("strategy must be stvd, random, or complementary")
        if budget_mode not in {"stvd", "ratio"}:
            raise ValueError("budget_mode must be stvd or ratio")
        if not 0.0 <= budget_ratio <= 1.0:
            raise ValueError("budget_ratio must be in [0, 1]")
        self.strategy = strategy
        self.budget_mode = budget_mode
        self.budget_ratio = float(budget_ratio)
        self.seed = int(seed)
        self.output_dir = Path(output_dir)
        self._dataset_template_cls = dataset_template_cls
        self.rows: List[Dict[str, Any]] = []
        self._installed = False
        self._original_prepare = None
        self._original_discard = None

    def install(self) -> None:
        """Install wrappers. Call :meth:`uninstall` in a finally block."""
        if self._installed:
            raise RuntimeError("adapter is already installed")
        if self._dataset_template_cls is None:
            from pcdet.datasets.dataset import DatasetTemplate
            self._dataset_template_cls = DatasetTemplate
        template_cls = self._dataset_template_cls
        self._original_prepare = template_cls.prepare_data
        self._original_discard = template_cls.input_point_discard
        adapter = self

        def wrapped_prepare(dataset_self: Any, data_dict: Dict[str, Any]):
            if dataset_self.training:
                raise RuntimeError("VirtualVoxelExperimentAdapter is evaluation-only")
            source_points = data_dict.get("points")
            if source_points is None or source_points.ndim != 2 or source_points.shape[1] < 1:
                raise ValueError("source-tagged points are required for virtual-voxel evaluation")
            dataset_self._virtual_voxel_experiment_lidar_points = source_points[source_points[:, -1] == 2].copy()
            dataset_self._virtual_voxel_experiment_frame_id = str(data_dict.get("frame_id", "unknown"))
            return adapter._original_prepare(dataset_self, data_dict)

        def wrapped_discard(dataset_self: Any, virtual_points: np.ndarray, bin_num: int = 2, rate: float = 0.8):
            return adapter._discard(dataset_self, virtual_points, bin_num, rate)

        template_cls.prepare_data = wrapped_prepare
        template_cls.input_point_discard = wrapped_discard
        self._installed = True

    def uninstall(self) -> None:
        """Restore the exact class methods that existed before :meth:`install`."""
        if not self._installed:
            return
        self._dataset_template_cls.prepare_data = self._original_prepare
        self._dataset_template_cls.input_point_discard = self._original_discard
        self._installed = False

    @staticmethod
    def _voxel_parameters(dataset_self: Any) -> tuple[np.ndarray, np.ndarray]:
        voxel_size = getattr(dataset_self.data_processor, "voxel_size", None)
        if voxel_size is None:
            raise RuntimeError("dataset data processor did not expose voxel_size")
        return np.asarray(dataset_self.point_cloud_range, dtype=np.float32), np.asarray(voxel_size, dtype=np.float32)

    def _select_stvd_ratio(
        self,
        virtual_points: np.ndarray,
        lidar_points: np.ndarray,
        stvd_points: np.ndarray,
        point_cloud_range: np.ndarray,
        voxel_size: np.ndarray,
        target_count: int,
        frame_id: str,
    ) -> VoxelSelection:
        """Use StVD-selected cells first, then fill deterministically for a ratio sweep."""
        candidate_keys = occupied_keys(virtual_points, point_cloud_range, voxel_size)
        stvd_keys = occupied_keys(stvd_points, point_cloud_range, voxel_size)
        candidate_lookup = {tuple(key) for key in candidate_keys}
        chosen = [tuple(key) for key in stvd_keys if tuple(key) in candidate_lookup][:target_count]
        if len(chosen) < target_count:
            remaining = sorted(candidate_lookup - set(chosen))
            token = f"{self.seed}:{frame_id}:stvd_ratio".encode("utf-8")
            rng = np.random.default_rng(int.from_bytes(hashlib.blake2b(token, digest_size=8).digest(), "little"))
            rng.shuffle(remaining)
            chosen.extend(remaining[:target_count - len(chosen)])
        virtual_keys = np.floor((virtual_points[:, :3] - point_cloud_range[:3]) / voxel_size).astype(np.int64)
        chosen_set = set(chosen)
        selected_mask = np.asarray([tuple(key) in chosen_set for key in virtual_keys])
        return summarize_selected_virtual_points(
            virtual_points[selected_mask], virtual_points, lidar_points, point_cloud_range, voxel_size, target_count
        )

    def _discard(self, dataset_self: Any, virtual_points: np.ndarray, bin_num: int, rate: float) -> np.ndarray:
        if self._original_discard is None:
            raise RuntimeError("adapter was not installed")
        lidar_points = getattr(dataset_self, "_virtual_voxel_experiment_lidar_points", None)
        frame_id = getattr(dataset_self, "_virtual_voxel_experiment_frame_id", "unknown")
        if lidar_points is None:
            raise RuntimeError("real LiDAR points were not captured before virtual-point discard")
        point_cloud_range, voxel_size = self._voxel_parameters(dataset_self)
        stvd_points = self._original_discard(dataset_self, virtual_points, bin_num=bin_num, rate=rate)
        candidate_count = len(occupied_keys(virtual_points, point_cloud_range, voxel_size))
        stvd_target = len(occupied_keys(stvd_points, point_cloud_range, voxel_size))
        target_count = stvd_target if self.budget_mode == "stvd" else int(np.floor(self.budget_ratio * candidate_count))

        if self.strategy == "stvd" and self.budget_mode == "stvd":
            selection = summarize_selected_virtual_points(
                stvd_points, virtual_points, lidar_points, point_cloud_range, voxel_size, target_count
            )
        elif self.strategy == "stvd":
            selection = self._select_stvd_ratio(
                virtual_points, lidar_points, stvd_points, point_cloud_range, voxel_size, target_count, frame_id
            )
        else:
            selection = select_virtual_voxels(
                virtual_points, lidar_points, point_cloud_range, voxel_size, target_count,
                self.strategy, self.seed, frame_id,
            )
        self._record(frame_id, selection)
        return selection.points

    def _record(self, frame_id: str, selection: VoxelSelection) -> None:
        row: Dict[str, Any] = {
            "frame_id": str(frame_id),
            "strategy": self.strategy,
            "budget_mode": self.budget_mode,
            "budget_ratio": self.budget_ratio,
            "seed": self.seed,
            "candidate_virtual_voxels": selection.candidate_voxel_count,
            "target_virtual_voxels": selection.target_voxel_count,
            "selected_virtual_voxels": selection.selected_voxel_count,
            "budget_shortfall": selection.shortfall,
            "overlap_virtual_voxels": selection.overlap_voxel_count,
            "overlap_rate": selection.overlap_voxel_count / max(selection.selected_voxel_count, 1),
            **selection.distance_bin_counts,
        }
        self.rows.append(row)

    def write_summary(self) -> Path:
        """Write per-frame JSONL and an aggregate JSON report in the run directory."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = self.output_dir / "voxel_statistics.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as handle:
            for row in self.rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        selected_total = sum(row["selected_virtual_voxels"] for row in self.rows)
        overlap_total = sum(row["overlap_virtual_voxels"] for row in self.rows)
        summary = {
            "frames": len(self.rows),
            "strategy": self.strategy,
            "budget_mode": self.budget_mode,
            "budget_ratio": self.budget_ratio,
            "seed": self.seed,
            "selected_virtual_voxels_total": selected_total,
            "overlap_virtual_voxels_total": overlap_total,
            "overlap_rate": overlap_total / max(selected_total, 1),
            "budget_shortfall_frames": sum(row["budget_shortfall"] != 0 for row in self.rows),
            "distance_bin_totals": {
                label: sum(row[label] for row in self.rows)
                for label in ("0-15m", "15-30m", "30-45m", "45m+")
            },
        }
        summary_path = self.output_dir / "voxel_statistics_summary.json"
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
        return summary_path
