import ast
from pathlib import Path
import unittest


SOURCE_PATH = Path(__file__).resolve().parents[2] / 'pcdet/models/roi_heads/ted_head.py'


class TedHeadV6QSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SOURCE_PATH.read_text(encoding='utf-8')
        cls.tree = ast.parse(cls.source)

    def test_flag_is_disabled_by_default(self):
        self.assertIn('self.v6q_export_enabled = False', self.source)

    def test_p_decode_uses_p_regression_and_fusion_classification(self):
        self.assertIn('cls_preds=rcnn_cls, box_preds=rcnn_reg_p', self.source)

    def test_only_fusion_box_updates_refinement_trajectory(self):
        assignments = []
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if not isinstance(target, ast.Subscript):
                    continue
                if not isinstance(target.value, ast.Name) or target.value.id != 'batch_dict':
                    continue
                key = target.slice
                if isinstance(key, ast.Constant) and key.value == 'rois':
                    assignments.append(ast.unparse(node.value))
        self.assertIn('batch_box_preds', assignments)
        self.assertNotIn('batch_box_preds_p', assignments)

    def test_payload_has_no_p_score(self):
        payload_block = self.source.split("batch_dict['v6q_payload'] =", 1)[1]
        payload_block = payload_block.split('return batch_dict', 1)[0]
        self.assertNotIn('rcnn_cls_p', payload_block)
        self.assertNotIn("'scores_p'", payload_block)

    def test_v6p_captures_stage0_proposal_scores_before_refinement(self):
        capture = "initial_proposal_scores = batch_dict['roi_scores'].detach().clone()"
        self.assertIn(capture, self.source)
        self.assertLess(self.source.index(capture), self.source.index('self.multi_grid_pool_aggregation'))

    def test_v6p_exports_original_score_semantics(self):
        self.assertIn("'initial_proposal_scores': initial_proposal_scores", self.source)
        self.assertIn("'scores_f_inference': scores_f_inference", self.source)
        self.assertIn("'scores_f_were_normalized': scores_f_were_normalized", self.source)
        self.assertIn("batch_dict.get('cls_preds_normalized', False)", self.source)
        self.assertIn('torch.sigmoid(scores)', self.source)

    def test_initial_proposals_are_mapped_back_before_gt_matching(self):
        self.assertIn(
            "initial_rois = self.pred_x_trans(initial_rois, 0, batch_dict['transform_param'])",
            self.source,
        )

    def test_original_fusion_mean_return_remains(self):
        self.assertIn(
            'return torch.mean(torch.stack(all_preds), 0), torch.mean(torch.stack(all_scores), 0)',
            self.source,
        )


if __name__ == '__main__':
    unittest.main()
