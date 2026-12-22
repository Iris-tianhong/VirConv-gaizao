import unittest

import numpy as np

from tools.experiments.virtual_voxel_sampling import input_voxel_keys, select_virtual_voxels


class VirtualVoxelSamplingTest(unittest.TestCase):
    def setUp(self):
        self.pc_range = np.array([0, -2, -1, 4, 2, 1], dtype=np.float32)
        self.voxel_size = np.array([1, 1, 1], dtype=np.float32)
        self.virtual = np.array([
            [0.1, 0.1, 0.1, 0., 1.], [0.2, 0.1, 0.1, 0., 1.],
            [1.1, 0.1, 0.1, 0., 1.], [2.1, 0.1, 0.1, 0., 1.],
        ], dtype=np.float32)
        self.lidar = np.array([[1.2, 0.1, 0.1, 0., 2.]], dtype=np.float32)

    def test_keys_and_complementary_selection(self):
        keys, valid = input_voxel_keys(self.virtual, self.pc_range, self.voxel_size)
        self.assertTrue(valid.all())
        self.assertEqual({tuple(key) for key in keys}, {(0, 2, 1), (1, 2, 1), (2, 2, 1)})
        result = select_virtual_voxels(
            self.virtual, self.lidar, self.pc_range, self.voxel_size,
            target_voxel_count=2, strategy="complementary", seed=7, frame_id="000001"
        )
        self.assertEqual(result.selected_voxel_count, 2)
        self.assertEqual(result.overlap_voxel_count, 0)

    def test_random_is_reproducible_and_preserves_whole_voxels(self):
        first = select_virtual_voxels(self.virtual, self.lidar, self.pc_range, self.voxel_size, 2, "random", 7, "000001")
        second = select_virtual_voxels(self.virtual, self.lidar, self.pc_range, self.voxel_size, 2, "random", 7, "000001")
        np.testing.assert_array_equal(first.points, second.points)
        self.assertEqual(first.selected_voxel_count, 2)
        self.assertEqual(first.candidate_voxel_count, 3)

    def test_shortfall_is_reported(self):
        result = select_virtual_voxels(self.virtual, self.lidar, self.pc_range, self.voxel_size, 10, "random", 7, "000001")
        self.assertEqual(result.selected_voxel_count, 3)
        self.assertEqual(result.shortfall, 7)


if __name__ == "__main__":
    unittest.main()
