"""VoxelBackBone8xFusion: L1 (conv_input output) and L2 (x_conv4 / x_conv3 output) residual image fusion."""
import torch
import torch.nn as nn

from ...utils import common_utils
from ...utils.spconv_utils import replace_feature, spconv
from ..fusion.voxel_fusion import PointFeatureFusionBlock
from .spconv_backbone import VoxelBackBone8x


LAYER_STRIDES = {
    'x_conv1': 1,
    'x_conv2': 2,
    'x_conv3': 4,
    'x_conv4': 8,
}


class VoxelBackBone8xFusion(VoxelBackBone8x):
    def __init__(self, model_cfg, input_channels, grid_size, voxel_size=None, point_cloud_range=None, **kwargs):
        super().__init__(model_cfg=model_cfg, input_channels=input_channels, grid_size=grid_size, **kwargs)
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range
        self.projector = None

        fusion_cfg = model_cfg.get('FUSION_CFG', None)
        fusion_enabled = bool(fusion_cfg is not None and fusion_cfg.get('ENABLED', False))
        adapter_dim = int(fusion_cfg.get('ADAPTER_DIM', 64)) if fusion_cfg is not None else 64
        modality_dropout = float(fusion_cfg.get('MODALITY_DROPOUT', 0.0)) if fusion_cfg is not None else 0.0

        l1_cfg = fusion_cfg.get('L1', {}) if fusion_cfg is not None else {}
        l2_cfg = fusion_cfg.get('L2', {}) if fusion_cfg is not None else {}
        self.l1_enabled = bool(fusion_enabled and l1_cfg.get('ENABLED', False))
        self.l2_enabled = bool(fusion_enabled and l2_cfg.get('ENABLED', False))

        self.fusion_l1 = None
        self.fusion_l2 = None

        if self.l1_enabled or self.l2_enabled:
            if self.voxel_size is None or self.point_cloud_range is None:
                raise ValueError('VoxelBackBone8xFusion requires voxel_size and point_cloud_range')

        # Isolate parameter init RNG so baseline weights/RNG stream stay identical.
        if self.l1_enabled:
            c_l1 = int(self.backbone_channels['x_conv1'])  # conv_input output channels (16)
            with torch.random.fork_rng(devices=[]):
                self.fusion_l1 = PointFeatureFusionBlock(
                    c_l=c_l1,
                    adapter_dim=adapter_dim,
                    c_i=l1_cfg.get('IMAGE_DIM', None),
                    operator_name=l1_cfg.get('OPERATOR', 'residual_mlp'),
                    extra_inputs=l1_cfg.get('EXTRA_INPUTS', []),
                    modality_dropout=modality_dropout,
                )

        if self.l2_enabled:
            l2_layers = list(l2_cfg.get('LAYERS', ['x_conv4']))
            with torch.random.fork_rng(devices=[]):
                modules = {}
                for layer_name in l2_layers:
                    if layer_name not in self.backbone_channels:
                        raise KeyError(f"Unsupported L2 layer '{layer_name}', valid: {sorted(self.backbone_channels)}")
                    c_layer = int(self.backbone_channels[layer_name])
                    modules[layer_name] = PointFeatureFusionBlock(
                        c_l=c_layer,
                        adapter_dim=adapter_dim,
                        c_i=l2_cfg.get('IMAGE_DIM', None),
                        operator_name=l2_cfg.get('OPERATOR', 'residual_mlp'),
                        extra_inputs=l2_cfg.get('EXTRA_INPUTS', []),
                        modality_dropout=modality_dropout,
                    )
                self.fusion_l2 = nn.ModuleDict(modules)

    def set_projector(self, projector):
        self.projector = projector

    def _fuse_sparse_tensor(self, sp_tensor, stride, fusion_block, batch_dict, stat_key):
        if self.projector is None:
            raise RuntimeError('Projector has not been attached to VoxelBackBone8xFusion')
        # spconv indices are ordered [batch_idx, z_idx, y_idx, x_idx]; get_voxel_centers flips [:, 1:4] to (x, y, z).
        voxel_centers = common_utils.get_voxel_centers(
            sp_tensor.indices[:, 1:4],
            downsample_times=stride,
            voxel_size=self.voxel_size,
            point_cloud_range=self.point_cloud_range,
        )
        batch_idx = sp_tensor.indices[:, 0].long()
        fused_features, raw_valid, eff_valid, _ = fusion_block(
            f_l=sp_tensor.features,
            xyz=voxel_centers,
            batch_idx=batch_idx,
            batch_dict=batch_dict,
            projector=self.projector,
        )
        stats = batch_dict.setdefault('fusion_stats', {})
        stats[f'{stat_key}_valid_ratio'] = float(raw_valid.float().mean().item()) if raw_valid.numel() > 0 else 0.0
        stats[f'{stat_key}_eff_valid_ratio'] = float(eff_valid.float().mean().item()) if eff_valid.numel() > 0 else 0.0
        return replace_feature(sp_tensor, fused_features)

    def forward(self, batch_dict):
        if not self.l1_enabled and not self.l2_enabled:
            return super().forward(batch_dict)

        voxel_features, voxel_coords = batch_dict['voxel_features'], batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']
        input_sp_tensor = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )

        x = self.conv_input(input_sp_tensor)
        if self.l1_enabled:
            x = self._fuse_sparse_tensor(x, stride=1, fusion_block=self.fusion_l1,
                                         batch_dict=batch_dict, stat_key='l1')

        x_conv1 = self.conv1(x)
        if self.l2_enabled and 'x_conv1' in self.fusion_l2:
            x_conv1 = self._fuse_sparse_tensor(x_conv1, stride=LAYER_STRIDES['x_conv1'],
                                               fusion_block=self.fusion_l2['x_conv1'],
                                               batch_dict=batch_dict, stat_key='l2_x_conv1')

        x_conv2 = self.conv2(x_conv1)
        if self.l2_enabled and 'x_conv2' in self.fusion_l2:
            x_conv2 = self._fuse_sparse_tensor(x_conv2, stride=LAYER_STRIDES['x_conv2'],
                                               fusion_block=self.fusion_l2['x_conv2'],
                                               batch_dict=batch_dict, stat_key='l2_x_conv2')

        x_conv3 = self.conv3(x_conv2)
        if self.l2_enabled and 'x_conv3' in self.fusion_l2:
            x_conv3 = self._fuse_sparse_tensor(x_conv3, stride=LAYER_STRIDES['x_conv3'],
                                               fusion_block=self.fusion_l2['x_conv3'],
                                               batch_dict=batch_dict, stat_key='l2_x_conv3')

        x_conv4 = self.conv4(x_conv3)
        if self.l2_enabled and 'x_conv4' in self.fusion_l2:
            x_conv4 = self._fuse_sparse_tensor(x_conv4, stride=LAYER_STRIDES['x_conv4'],
                                               fusion_block=self.fusion_l2['x_conv4'],
                                               batch_dict=batch_dict, stat_key='l2')

        # Aggregate l2_valid_ratio across enabled L2 layers if x_conv4 wasn't the sole layer
        if self.l2_enabled and 'l2_valid_ratio' not in batch_dict.get('fusion_stats', {}):
            vals = [batch_dict['fusion_stats'][f'l2_{k}_valid_ratio'] for k in self.fusion_l2.keys()]
            batch_dict['fusion_stats']['l2_valid_ratio'] = float(sum(vals) / max(len(vals), 1))

        # Residual-fused x_conv4 feeds BOTH conv_out (BEV RPN) and multi_scale_3d_features (RoI Grid Pooling).
        out = self.conv_out(x_conv4)

        batch_dict.update({
            'encoded_spconv_tensor': out,
            'encoded_spconv_tensor_stride': 8
        })
        batch_dict.update({
            'multi_scale_3d_features': {
                'x_conv1': x_conv1,
                'x_conv2': x_conv2,
                'x_conv3': x_conv3,
                'x_conv4': x_conv4,
            }
        })
        batch_dict.update({
            'multi_scale_3d_strides': {
                'x_conv1': 1,
                'x_conv2': 2,
                'x_conv3': 4,
                'x_conv4': 8,
            }
        })
        return batch_dict
