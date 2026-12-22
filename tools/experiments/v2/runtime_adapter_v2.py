"""Process-local distance-stratified sampling adapter for VirConv-T evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

import numpy as np

from .virtual_voxel_sampling_v2 import (
    STRATA,
    StratifiedSelection,
    select_stratified_virtual_voxels,
    stvd_stratum_budgets,
    summarize_stratified_selection,
)


class DistanceStratifiedExperimentAdapter:
    """Temporarily enforce StVD's distance-stratum budgets in an evaluation process."""

    def __init__(
        self,
        strategy: str,
        seed: int,
        output_dir: Path,
        dataset_template_cls: Optional[Type[Any]] = None,
    ) -> None:
        if strategy not in {"stvd", "random_stratified", "complementary_stratified"}:
            raise ValueError("strategy must be stvd, random_stratified, or complementary_stratified")
        self.strategy = strategy
        self.seed = int(seed)
        self.output_dir = Path(output_dir)
        self._dataset_template_cls = dataset_template_cls
        self._original_prepare = None
        self._original_discard = None
        self._installed = False
        self.rows: List[Dict[str, Any]] = []

    def install(self) -> None:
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
                raise RuntimeError("DistanceStratifiedExperimentAdapter is evaluation-only")
            dataset_self._v2_frame_id = str(data_dict.get("frame_id", "unknown"))
            dataset_self._v2_branch_id = 0
            dataset_self._v2_lidar_by_branch = {}
            if dataset_self.x_trans is None:
                points = data_dict["points"]
                dataset_self._v2_lidar_by_branch[0] = points[points[:, -1] == 2].copy()
                return adapter._original_prepare(dataset_self, data_dict)

            original_input_transform = dataset_self.x_trans.input_transform

            def capture_transformed_lidar(data_dict: Dict[str, Any], trans_boxes: bool = False):
                transformed = original_input_transform(data_dict, trans_boxes=trans_boxes)
                for branch_id in range(dataset_self.rot_num):
                    suffix = "" if branch_id == 0 else str(branch_id)
                    branch_points = transformed["points" + suffix]
                    dataset_self._v2_lidar_by_branch[branch_id] = branch_points[branch_points[:, -1] == 2].copy()
                return transformed

            dataset_self.x_trans.input_transform = capture_transformed_lidar
            try:
                return adapter._original_prepare(dataset_self, data_dict)
            finally:
                dataset_self.x_trans.input_transform = original_input_transform

        def wrapped_discard(dataset_self: Any, virtual_points: np.ndarray, bin_num: int = 2, rate: float = 0.8):
            return adapter._discard(dataset_self, virtual_points, bin_num, rate)

        template_cls.prepare_data = wrapped_prepare
        template_cls.input_point_discard = wrapped_discard
        self._installed = True

    def uninstall(self) -> None:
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

    def _discard(self, dataset_self: Any, virtual_points: np.ndarray, bin_num: int, rate: float) -> np.ndarray:
        if self._original_discard is None:
            raise RuntimeError("adapter was not installed")
        branch_id = int(getattr(dataset_self, "_v2_branch_id", 0))
        frame_id = str(getattr(dataset_self, "_v2_frame_id", "unknown"))
        lidar_by_branch = getattr(dataset_self, "_v2_lidar_by_branch", {})
        if branch_id not in lidar_by_branch:
            raise RuntimeError(f"missing transformed LiDAR points for frame={frame_id}, branch={branch_id}")
        lidar_points = lidar_by_branch[branch_id]
        point_cloud_range, voxel_size = self._voxel_parameters(dataset_self)
        stvd_points = self._original_discard(dataset_self, virtual_points, bin_num=bin_num, rate=rate)
        budgets = stvd_stratum_budgets(stvd_points, point_cloud_range, voxel_size)
        if self.strategy == "stvd":
            selection = summarize_stratified_selection(
                stvd_points, virtual_points, lidar_points, point_cloud_range, voxel_size, budgets
            )
        else:
            selection = select_stratified_virtual_voxels(
                virtual_points, lidar_points, point_cloud_range, voxel_size, budgets,
                self.strategy, self.seed, frame_id, branch_id,
            )
        self._record(frame_id, branch_id, selection)
        dataset_self._v2_branch_id = branch_id + 1
        return selection.points

    def _record(self, frame_id: str, branch_id: int, selection: StratifiedSelection) -> None:
        for stratum in STRATA:
            selected = selection.selected_by_stratum[stratum]
            overlap = selection.overlap_by_stratum[stratum]
            self.rows.append({
                "frame_id": frame_id,
                "branch_id": branch_id,
                "stratum": stratum,
                "strategy": self.strategy,
                "seed": self.seed,
                "candidate_voxels": selection.candidate_by_stratum[stratum],
                "target_voxels": selection.target_by_stratum[stratum],
                "selected_voxels": selected,
                "shortfall": selection.shortfall_by_stratum[stratum],
                "overlap_voxels": overlap,
                "overlap_rate": overlap / max(selected, 1),
            })

    def write_summary(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = self.output_dir / "voxel_statistics.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as handle:
            for row in self.rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        call_ids = {(row["frame_id"], row["branch_id"]) for row in self.rows}
        frame_ids = {row["frame_id"] for row in self.rows}
        selected_total = sum(row["selected_voxels"] for row in self.rows)
        overlap_total = sum(row["overlap_voxels"] for row in self.rows)
        calls_with_shortfall = {
            (row["frame_id"], row["branch_id"])
            for row in self.rows if row["shortfall"] != 0
        }
        stratum_totals = {
            stratum: {
                "candidate_voxels": sum(row["candidate_voxels"] for row in self.rows if row["stratum"] == stratum),
                "target_voxels": sum(row["target_voxels"] for row in self.rows if row["stratum"] == stratum),
                "selected_voxels": sum(row["selected_voxels"] for row in self.rows if row["stratum"] == stratum),
                "overlap_voxels": sum(row["overlap_voxels"] for row in self.rows if row["stratum"] == stratum),
            }
            for stratum in STRATA
        }
        summary = {
            "strategy": self.strategy,
            "seed": self.seed,
            "evaluation_scenes": len(frame_ids),
            "selection_calls": len(call_ids),
            "selected_virtual_voxels_total": selected_total,
            "mean_selected_voxels_per_branch": selected_total / max(len(call_ids), 1),
            "mean_selected_voxels_per_scene_all_branches": selected_total / max(len(frame_ids), 1),
            "overlap_virtual_voxels_total": overlap_total,
            "overlap_rate": overlap_total / max(selected_total, 1),
            "selection_calls_with_shortfall": len(calls_with_shortfall),
            "stratum_totals": stratum_totals,
        }
        summary_path = self.output_dir / "voxel_statistics_summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary_path
