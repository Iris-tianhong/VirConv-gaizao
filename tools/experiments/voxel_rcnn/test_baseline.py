"""Offline checks, run from VirConv root. No spconv or compiled operators required."""
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch
import yaml

from . import checkpoint
from .evaluate import check_split, parse_ap


class BaselineTest(unittest.TestCase):
    def test_actual_weights_and_layouts(self):
        state = checkpoint.read_state(checkpoint.DEFAULT)
        self.assertEqual(tuple(state['roi_head.shared_fc_layer.0.weight'].shape), (256, 216 * 96))
        self.assertEqual(tuple(state['dense_head.conv_cls.weight'].shape), (2, 256, 1, 1))
        for layout, axes in [('KKKIO', (0, 1, 2, 3, 4)), ('KKKOI', (0, 1, 2, 4, 3)),
                             ('OKKKI', (4, 0, 1, 2, 3))]:
            model = Mock()
            target = {k: v.permute(axes) if v.ndim == 5 else v for k, v in state.items()}
            model.state_dict.return_value = target
            audit = checkpoint.load_checked(model, checkpoint.DEFAULT)
            self.assertEqual(audit['spconv_layout'], layout)
            self.assertEqual(audit['spconv_kernels'], 12)
            args, kwargs = model.load_state_dict.call_args
            self.assertTrue(kwargs['strict'])
            for key, expected in target.items():
                self.assertTrue(torch.equal(args[0][key], expected), key)
        del target['roi_head.cls_pred_layer.bias']
        with self.assertRaisesRegex(ValueError, 'unexpected'):
            checkpoint.load_checked(model, checkpoint.DEFAULT)

    def test_strict_ap(self):
        report = ''
        for suffix, values in [('', '90, 84.53, 80'), ('_R40', '92, 86, 81')]:
            report += f'Car AP{suffix}@0.70, 0.70, 0.70:\nbbox AP:1,2,3\nbev AP:4,5,6\n3d   AP:{values}\n'
        report += 'Car AP@0.70, 0.50, 0.50:\n3d   AP:99, 98, 97\n'
        metrics = dict(zip(('Car_3d/easy_R40', 'Car_3d/moderate_R40', 'Car_3d/hard_R40'), (92, 86, 81)))
        result = parse_ap(report, metrics)
        self.assertEqual(result['delta_moderate_R11_pp'], -0.01)
        self.assertEqual(result['R40']['moderate'], 86)
        metrics['Car_3d/moderate_R40'] = 84.53
        with self.assertRaises(ValueError):
            parse_ap(report, metrics)

    def test_val_order(self):
        ids = [f'{i:06}' for i in range(3769)]
        infos = [dict(point_cloud=dict(lidar_idx=x), image=dict(image_idx=x), annos={}) for x in ids]
        check_split(ids, infos)
        for invalid in (ids[:-1], ids[::-1], [ids[0]] * len(ids)):
            with self.assertRaises(ValueError):
                check_split(invalid, infos)

    def test_local_configs(self):
        root = Path(__file__).parent
        cfg = yaml.safe_load((root / 'voxel_rcnn_car.yaml').read_text(encoding='utf8'))
        data = yaml.safe_load((root / cfg['DATA_CONFIG']['_BASE_CONFIG_']).read_text(encoding='utf8'))
        self.assertEqual(cfg['CLASS_NAMES'], ['Car'])
        self.assertTrue(data['FOV_POINTS_ONLY'])
        self.assertEqual(data['DATA_PROCESSOR'][-1]['MAX_NUMBER_OF_VOXELS']['test'], 40000)
        self.assertFalse(cfg['MODEL']['POST_PROCESSING']['WBF'])
        self.assertEqual(cfg['MODEL']['ROI_HEAD']['NMS_CONFIG']['TEST']['NMS_POST_MAXSIZE'], 100)


if __name__ == '__main__':
    unittest.main()
