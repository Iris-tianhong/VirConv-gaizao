"""Build the Car detector without mutating the project's model registries."""
from pathlib import Path

import yaml
from easydict import EasyDict

from pcdet.models.backbones_3d.spconv_backbone import VoxelBackBone8x
from pcdet.models.detectors.voxel_rcnn import VoxelRCNN
from .anchor_head_single import AnchorHeadSingle
from .voxelrcnn_head import VoxelRCNNHead


def read_config():
    root = Path(__file__).resolve().parent
    config = yaml.safe_load((root / 'voxel_rcnn_car.yaml').read_text(encoding='utf8'))
    overrides = config['DATA_CONFIG']
    base = root / overrides.pop('_BASE_CONFIG_')
    data = yaml.safe_load(base.read_text(encoding='utf8'))
    data.update(overrides)
    config['DATA_CONFIG'] = data
    return EasyDict(config)


class CarVoxelRCNN(VoxelRCNN):
    def build_backbone_3d(self, model_info_dict):
        info = model_info_dict
        net = VoxelBackBone8x(self.model_cfg.BACKBONE_3D, info['num_point_features'], info['grid_size'])
        info['num_point_features'] = net.num_point_features
        info['backbone_channels'] = net.backbone_channels
        info['module_list'].append(net)
        return net, info

    def build_dense_head(self, model_info_dict):
        info = model_info_dict
        head = AnchorHeadSingle(self.model_cfg.DENSE_HEAD, info['num_bev_features_post'],
                                self.num_class, self.class_names, info['grid_size'],
                                info['point_cloud_range'], predict_boxes_when_training=True)
        info['module_list'].append(head)
        return head, info

    def build_roi_head(self, model_info_dict):
        info = model_info_dict
        head = VoxelRCNNHead(info['backbone_channels'], self.model_cfg.ROI_HEAD,
                             info['point_cloud_range'], info['voxel_size'], num_class=1)
        info['module_list'].append(head)
        return head, info
