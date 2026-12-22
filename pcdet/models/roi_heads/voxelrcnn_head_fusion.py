"""VoxelRCNNHeadFusion: L3 RoI Grid Point (6x6x6=216 points) residual image fusion before flatten -> shared FC."""
import torch

from ..fusion.voxel_fusion import PointFeatureFusionBlock
from .voxelrcnn_head import VoxelRCNNHead


class VoxelRCNNHeadFusion(VoxelRCNNHead):
    def __init__(self, input_channels=None, model_cfg=None, point_cloud_range=None, voxel_size=None,
                 num_class=1, backbone_channels=None, **kwargs):
        super().__init__(
            input_channels=input_channels,
            model_cfg=model_cfg,
            point_cloud_range=point_cloud_range,
            voxel_size=voxel_size,
            num_class=num_class,
            backbone_channels=backbone_channels,
            **kwargs
        )
        self.projector = None

        fusion_cfg = model_cfg.get('FUSION_CFG', None)
        fusion_enabled = bool(fusion_cfg is not None and fusion_cfg.get('ENABLED', False))
        adapter_dim = int(fusion_cfg.get('ADAPTER_DIM', 64)) if fusion_cfg is not None else 64
        modality_dropout = float(fusion_cfg.get('MODALITY_DROPOUT', 0.0)) if fusion_cfg is not None else 0.0

        l3_cfg = fusion_cfg.get('L3', {}) if fusion_cfg is not None else {}
        self.l3_enabled = bool(fusion_enabled and l3_cfg.get('ENABLED', False))
        self.fusion_l3 = None

        if self.l3_enabled:
            # Dynamically match pooled per-grid-point feature dimension (self.pooled_feature_channels).
            with torch.random.fork_rng(devices=[]):
                self.fusion_l3 = PointFeatureFusionBlock(
                    c_l=self.pooled_feature_channels,
                    adapter_dim=adapter_dim,
                    c_i=l3_cfg.get('IMAGE_DIM', None),
                    operator_name=l3_cfg.get('OPERATOR', 'residual_mlp'),
                    extra_inputs=l3_cfg.get('EXTRA_INPUTS', []),
                    modality_dropout=modality_dropout,
                )

    def set_projector(self, projector):
        self.projector = projector

    def forward(self, batch_dict):
        if not self.l3_enabled:
            return super().forward(batch_dict)

        if self.projector is None:
            raise RuntimeError('Projector has not been attached to VoxelRCNNHeadFusion')

        targets_dict = self.proposal_layer(
            batch_dict, nms_config=self.model_cfg.NMS_CONFIG['TRAIN' if self.training else 'TEST']
        )
        if self.training:
            targets_dict = self.assign_targets(batch_dict)
            batch_dict['rois'] = targets_dict['rois']
            batch_dict['roi_labels'] = targets_dict['roi_labels']

        # pooled_features: (B * N_rois, G^3, C_L); roi_grid_xyz: (B, N_rois * G^3, 3) in augmented LiDAR frame
        pooled_features, roi_grid_xyz, local_grid_xyz = self.roi_grid_pool(batch_dict, return_grid_xyz=True)

        batch_size = batch_dict['batch_size']
        num_rois_total, num_grid_pts, c_l = pooled_features.shape
        rois_per_batch = num_rois_total // batch_size
        total_query_pts = num_rois_total * num_grid_pts

        f_l_flat = pooled_features.reshape(total_query_pts, c_l)
        xyz_flat = roi_grid_xyz.reshape(total_query_pts, 3)
        local_xyz_flat = local_grid_xyz.reshape(total_query_pts, 3)
        batch_idx = torch.arange(batch_size, device=f_l_flat.device, dtype=torch.long).repeat_interleave(
            rois_per_batch * num_grid_pts
        )

        # Normalize local grid coordinates by half box size to [-1, 1] for optional EXTRA_INPUTS
        rois_flat = batch_dict['rois'].reshape(num_rois_total, -1)[:, 3:6].clamp_min(1e-3)
        rel_local_xyz = (local_grid_xyz / (0.5 * rois_flat.unsqueeze(1))).reshape(total_query_pts, 3)

        fused_flat, raw_valid, eff_valid, _ = self.fusion_l3(
            f_l=f_l_flat,
            xyz=xyz_flat,
            batch_idx=batch_idx,
            batch_dict=batch_dict,
            projector=self.projector,
            extra_ctx={
                'local_grid_xyz': rel_local_xyz,
                'raw_local_grid_xyz': local_xyz_flat,
            },
        )

        stats = batch_dict.setdefault('fusion_stats', {})
        stats['l3_valid_ratio'] = float(raw_valid.float().mean().item()) if raw_valid.numel() > 0 else 0.0
        stats['l3_eff_valid_ratio'] = float(eff_valid.float().mean().item()) if eff_valid.numel() > 0 else 0.0

        if self.training and 'reg_valid_mask' in targets_dict:
            fg_roi_mask = targets_dict['reg_valid_mask'].reshape(num_rois_total) > 0
            valid_per_roi = raw_valid.reshape(num_rois_total, num_grid_pts).float().mean(dim=1)
            fg_count = int(fg_roi_mask.sum().item())
            stats['l3_fg_roi_count'] = fg_count
            if fg_count > 0:
                stats['l3_fg_valid_ratio'] = float(valid_per_roi[fg_roi_mask].mean().item())
            else:
                stats['l3_fg_valid_ratio'] = 0.0

        pooled_features = fused_flat.reshape(num_rois_total, -1)
        shared_features = self.shared_fc_layer(pooled_features)
        rcnn_cls = self.cls_pred_layer(self.cls_fc_layers(shared_features))
        rcnn_reg = self.reg_pred_layer(self.reg_fc_layers(shared_features))

        if not self.training:
            batch_cls_preds, batch_box_preds = self.generate_predicted_boxes(
                batch_size=batch_size, rois=batch_dict['rois'], cls_preds=rcnn_cls, box_preds=rcnn_reg
            )
            batch_dict['batch_cls_preds'] = batch_cls_preds
            batch_dict['batch_box_preds'] = batch_box_preds
            batch_dict['cls_preds_normalized'] = False
        else:
            targets_dict['rcnn_cls'] = rcnn_cls
            targets_dict['rcnn_reg'] = rcnn_reg
            self.forward_ret_dict = targets_dict

        return batch_dict
