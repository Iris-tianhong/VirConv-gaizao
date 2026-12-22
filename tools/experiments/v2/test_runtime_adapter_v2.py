import tempfile
import unittest
from pathlib import Path

from tools.experiments.runtime_adapter_v2 import DistanceStratifiedExperimentAdapter


class FakeDatasetTemplate:
    def prepare_data(self, data_dict):
        return data_dict

    def input_point_discard(self, points, bin_num=2, rate=0.8):
        return points


class FakeTransform:
    def input_transform(self, data_dict, trans_boxes=False):
        for branch_id in range(3):
            suffix = "" if branch_id == 0 else str(branch_id)
            data_dict["points" + suffix] = data_dict["points"].copy()
        return data_dict


class TransformingFakeDatasetTemplate(FakeDatasetTemplate):
    def __init__(self):
        self.training = False
        self.rot_num = 3
        self.x_trans = FakeTransform()

    def prepare_data(self, data_dict):
        return self.x_trans.input_transform(data_dict={**data_dict})


class V2AdapterTest(unittest.TestCase):
    def test_restore_original_methods(self):
        original_prepare = FakeDatasetTemplate.prepare_data
        original_discard = FakeDatasetTemplate.input_point_discard
        adapter = DistanceStratifiedExperimentAdapter(
            "random_stratified", 1024, Path(tempfile.mkdtemp()), FakeDatasetTemplate
        )
        adapter.install()
        self.assertIsNot(FakeDatasetTemplate.prepare_data, original_prepare)
        self.assertIsNot(FakeDatasetTemplate.input_point_discard, original_discard)
        adapter.uninstall()
        self.assertIs(FakeDatasetTemplate.prepare_data, original_prepare)
        self.assertIs(FakeDatasetTemplate.input_point_discard, original_discard)

    def test_rejects_unknown_strategy(self):
        with self.assertRaises(ValueError):
            DistanceStratifiedExperimentAdapter("global_cd", 1024, Path(tempfile.mkdtemp()), FakeDatasetTemplate)

    def test_x_transform_keyword_call_captures_each_branch_lidar(self):
        adapter = DistanceStratifiedExperimentAdapter(
            "random_stratified", 1024, Path(tempfile.mkdtemp()), TransformingFakeDatasetTemplate
        )
        adapter.install()
        dataset = TransformingFakeDatasetTemplate()
        points = __import__("numpy").array([[1., 0., 0., 0., 2.], [2., 0., 0., 0., 1.]], dtype="float32")
        try:
            dataset.prepare_data({"frame_id": "000001", "points": points})
            self.assertEqual(set(dataset._v2_lidar_by_branch), {0, 1, 2})
            self.assertEqual(dataset._v2_lidar_by_branch[2].shape[0], 1)
        finally:
            adapter.uninstall()


if __name__ == "__main__":
    unittest.main()
