"""Frozen OpenPCDet SECOND for VirConv. No changes to shared registries."""
import hashlib
import inspect

import torch

from pcdet.models.backbones_3d.spconv_backbone import VoxelBackBone8x
from pcdet.models.dense_heads.anchor_head_single import AnchorHeadSingle
from pcdet.models.detectors.detector3d_template import Detector3DTemplate

SHA256 = '33e337b9ad2c2efad974f4827045551ffad272c7df3de8d44bee174f7e2d5136'


class SecondHead(AnchorHeadSingle):
    def forward(self, batch):
        # SECOND uses the complete anchor grid, including currently empty cells.
        self.anchors = self.anchors_root
        x = batch['st_features_2d']
        logits, boxes, directions = [
            layer(x).permute(0, 2, 3, 1).contiguous()
            for layer in (self.conv_cls, self.conv_box, self.conv_dir_cls)
        ]
        cls, boxes = self.generate_predicted_boxes(batch['batch_size'], logits, boxes, directions)
        batch.update(batch_cls_preds=cls, batch_box_preds=boxes, cls_preds_normalized=False)
        return batch


class SECONDNet(Detector3DTemplate):
    def __init__(self, config, dataset):
        super().__init__(config, len(dataset.class_names), dataset)
        self.module_list = self.build_networks()

    def build_backbone_3d(self, model_info_dict):
        info = model_info_dict
        net = VoxelBackBone8x(self.model_cfg.BACKBONE_3D, info['num_point_features'], info['grid_size'])
        info['num_point_features'] = net.num_point_features
        info['module_list'].append(net)
        return net, info

    def build_dense_head(self, model_info_dict):
        info = model_info_dict
        head = SecondHead(self.model_cfg.DENSE_HEAD, info['num_bev_features_post'],
                          self.num_class, self.class_names, info['grid_size'],
                          info['point_cloud_range'], predict_boxes_when_training=False)
        info['module_list'].append(head)
        return head, info

    def forward(self, batch):
        if self.training:
            raise RuntimeError('Stage 0 is inference only')
        for layer in self.module_list:
            batch = layer(batch)
        return self.post_processing(batch)[0]


def load_frozen(cfg, dataset, path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError('Expected the audited second_7862.pth, got SHA256 ' + digest)
    kwargs = {'weights_only': True} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    ckpt = torch.load(str(path), map_location='cpu', **kwargs)
    state = ckpt['model_state']
    model = SECONDNet(cfg, dataset)
    target = model.state_dict()
    # Infer a single layout from the non-square input layer. Even equal-channel
    # kernels require conversion for KKKOI despite having the same shape.
    key = 'backbone_3d.conv_input.0.weight'
    layouts = {'KKKIO': (0, 1, 2, 3, 4), 'KKKOI': (0, 1, 2, 4, 3), 'OKKKI': (4, 0, 1, 2, 3)}
    matches = [name for name, axes in layouts.items()
               if state[key].permute(*axes).shape == target[key].shape]
    if len(matches) != 1:
        raise RuntimeError('Unknown spconv layout: ' + str(target[key].shape))
    layout = matches[0]
    for k, tensor in state.items():
        if tensor.ndim == 5:
            state[k] = tensor.permute(*layouts[layout]).contiguous()
    if set(state) != set(target):
        raise RuntimeError('Checkpoint keys differ: ' + str(set(state) ^ set(target)))
    model.load_state_dict(state, strict=True)
    audit = dict(sha256=digest, epoch=int(ckpt['epoch']), tensors=len(state), layout=layout)
    print('Strict load OK', audit, flush=True)
    return model.cuda().eval(), audit
