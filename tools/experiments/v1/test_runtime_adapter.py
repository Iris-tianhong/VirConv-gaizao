import tempfile
import unittest
from pathlib import Path

from tools.experiments.runtime_adapter import VirtualVoxelExperimentAdapter


class FakeDatasetTemplate:
    def prepare_data(self, data_dict):
        return data_dict

    def input_point_discard(self, points, bin_num=2, rate=0.8):
        return points


class AdapterTest(unittest.TestCase):
    def test_uninstall_restores_original_methods(self):
        original_prepare = FakeDatasetTemplate.prepare_data
        original_discard = FakeDatasetTemplate.input_point_discard
        adapter = VirtualVoxelExperimentAdapter(
            "random", "stvd", 0.2, 1024, Path(tempfile.mkdtemp()), dataset_template_cls=FakeDatasetTemplate
        )
        adapter.install()
        self.assertIsNot(FakeDatasetTemplate.prepare_data, original_prepare)
        self.assertIsNot(FakeDatasetTemplate.input_point_discard, original_discard)
        adapter.uninstall()
        self.assertIs(FakeDatasetTemplate.prepare_data, original_prepare)
        self.assertIs(FakeDatasetTemplate.input_point_discard, original_discard)

    def test_rejects_invalid_strategy(self):
        with self.assertRaises(ValueError):
            VirtualVoxelExperimentAdapter("road", "stvd", 0.2, 1024, Path(tempfile.mkdtemp()))


if __name__ == "__main__":
    unittest.main()
