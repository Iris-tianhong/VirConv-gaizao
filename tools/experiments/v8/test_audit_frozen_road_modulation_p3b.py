import unittest

try:
    import torch
    from tools.experiments.v8.audit_frozen_road_modulation_p3b import (
        audit_states)
except ImportError:
    torch = None
    audit_states = None


class FrozenRoadModulationAuditTest(unittest.TestCase):
    def setUp(self):
        if torch is None:
            self.skipTest('PyTorch is not installed in this local environment')

    def test_only_adapter_and_global_step_changes_pass(self):
        baseline = {
            'global_step': torch.tensor([2]),
            'backbone.weight': torch.tensor([1.0]),
            'backbone.bn.running_mean': torch.tensor([0.0]),
        }
        p3b = {
            'global_step': torch.tensor([10]),
            'backbone.weight': torch.tensor([1.0]),
            'backbone.bn.running_mean': torch.tensor([0.0]),
            'backbone.road_adapter_p3b.mlp.weight': torch.tensor([0.2]),
        }
        result = audit_states(baseline, p3b)
        self.assertTrue(result['passed'])
        self.assertEqual(result['changed_non_adapter_count'], 0)
        self.assertEqual(result['changed_bn_buffer_count'], 0)

    def test_changed_frozen_weight_fails(self):
        baseline = {'backbone.weight': torch.tensor([1.0])}
        p3b = {
            'backbone.weight': torch.tensor([1.1]),
            'backbone.road_adapter_p3b.mlp.weight': torch.tensor([0.2]),
        }
        result = audit_states(baseline, p3b)
        self.assertFalse(result['passed'])
        self.assertIn('backbone.weight', result['changed_non_adapter'])


if __name__ == '__main__':
    unittest.main()
