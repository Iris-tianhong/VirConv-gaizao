import unittest

from tools.experiments.validate_distance_stratified_v2 import validate_rows


class ValidatorTest(unittest.TestCase):
    def test_mismatched_stratum_count_is_rejected(self):
        rows = [{
            "strategy": "random_stratified", "seed": 1024, "frame_id": "000001", "branch_id": 0,
            "stratum": "0-15m", "target_voxels": 5, "selected_voxels": 4, "shortfall": 1,
        }]
        self.assertEqual(
            validate_rows(rows),
            [
                "random_stratified seed=1024 frame=000001 branch=0 stratum=0-15m: shortfall=1",
                "random_stratified seed=1024 frame=000001 branch=0 stratum=0-15m: selected=4 target=5",
            ],
        )

    def test_exact_budget_passes(self):
        rows = [{
            "strategy": "complementary_stratified", "seed": 1024, "frame_id": "000001", "branch_id": 1,
            "stratum": "45m+", "target_voxels": 5, "selected_voxels": 5, "shortfall": 0,
        }]
        self.assertEqual(validate_rows(rows), [])


if __name__ == "__main__":
    unittest.main()
