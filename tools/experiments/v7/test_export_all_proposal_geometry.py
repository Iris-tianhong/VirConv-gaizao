import inspect
import unittest

import numpy as np

from tools.experiments.v7 import export_all_proposal_geometry as module


class TestAllProposalGeometry(unittest.TestCase):
    def test_loader_source_is_label_blind(self):
        source = inspect.getsource(module.load_label_blind_export)
        for forbidden in ('matched', 'gt_index', 'gain', 'route_label'):
            self.assertNotIn(forbidden, source)

    def test_feature_order_is_unique(self):
        self.assertEqual(len(module.FEATURE_NAMES), len(set(module.FEATURE_NAMES)))

    def test_safe_ratio_empty_is_nan(self):
        self.assertTrue(np.isnan(module._safe_ratio(0, 0)))


if __name__ == '__main__':
    unittest.main()
