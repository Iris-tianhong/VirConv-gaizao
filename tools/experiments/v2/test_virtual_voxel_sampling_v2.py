import unittest

import numpy as np

from tools.experiments.virtual_voxel_sampling_v2 import (
    STRATA,
    select_stratified_virtual_voxels,
    stvd_stratum_budgets,
)


class StratifiedSelectionTest(unittest.TestCase):
    def setUp(self):
        self.pc_range = np.array([0, -2, -1, 60, 2, 1], dtype=np.float32)
        self.voxel_size = np.array([1, 1, 1], dtype=np.float32)
        self.virtual = np.array([
            [5.1, 0.1, 0.1, 0., 1.], [5.2, 0.1, 0.1, 0., 1.],
            [20.1, 0.1, 0.1, 0., 1.], [21.1, 0.1, 0.1, 0., 1.],
            [35.1, 0.1, 0.1, 0., 1.], [50.1, 0.1, 0.1, 0., 1.],
        ], dtype=np.float32)
        self.lidar = np.array([[20.2, 0.1, 0.1, 0., 2.]], dtype=np.float32)

    def test_budget_is_preserved_in_every_stratum(self):
        stvd = self.virtual[[0, 2, 4, 5]]
        budgets = stvd_stratum_budgets(stvd, self.pc_range, self.voxel_size)
        result = select_stratified_virtual_voxels(
            self.virtual, self.lidar, self.pc_range, self.voxel_size, budgets,
            "random_stratified", 1024, "000001", 0,
        )
        self.assertEqual(result.selected_by_stratum, budgets)
        self.assertEqual(result.shortfall_by_stratum, {name: 0 for name in STRATA})

    def test_complementary_avoids_lidar_overlap_within_fixed_budget(self):
        budgets = {"0-15m": 0, "15-30m": 1, "30-45m": 0, "45m+": 0}
        result = select_stratified_virtual_voxels(
            self.virtual, self.lidar, self.pc_range, self.voxel_size, budgets,
            "complementary_stratified", 1024, "000001", 0,
        )
        self.assertEqual(result.selected_by_stratum, budgets)
        self.assertEqual(result.overlap_by_stratum["15-30m"], 0)

    def test_shortfall_is_reported_per_stratum(self):
        budgets = {"0-15m": 2, "15-30m": 3, "30-45m": 0, "45m+": 0}
        result = select_stratified_virtual_voxels(
            self.virtual, self.lidar, self.pc_range, self.voxel_size, budgets,
            "random_stratified", 1024, "000001", 0,
        )
        self.assertEqual(result.shortfall_by_stratum["15-30m"], 1)


if __name__ == "__main__":
    unittest.main()
