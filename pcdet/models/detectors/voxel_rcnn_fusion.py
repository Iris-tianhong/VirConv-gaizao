"""VoxelRCNNFusion detector: coordinates shared ImageAdapter, unified Projector, and valid-ratio logging."""
import torch

from ...utils.spconv_utils import find_all_spconv_keys
from ..fusion.image_adapter import ImageAdapter
from ..fusion.projector import PointImageProjector
from ..fusion.voxel_fusion import sample_frame_keep_mask
from .voxel_rcnn import VoxelRCNN


class VoxelRCNNFusion(VoxelRCNN):
    def __init__(self, model_cfg, num_class, dataset):
        self.fusion_cfg = model_cfg.get('FUSION', None)
        if self.fusion_cfg is not None:
            if model_cfg.get('BACKBONE_3D', None) is not None:
                model_cfg.BACKBONE_3D['FUSION_CFG'] = self.fusion_cfg
            if model_cfg.get('ROI_HEAD', None) is not None:
                model_cfg.ROI_HEAD['FUSION_CFG'] = self.fusion_cfg

        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)

        self.any_fusion_active = self._check_any_fusion_active(self.fusion_cfg)
        self.image_adapter = None
        self.projector = None
        self.valid_log_interval = int(self.fusion_cfg.get('LOG_VALID_INTERVAL', 50)) if self.fusion_cfg else 0

        if self.any_fusion_active:
            img_cfg = self.fusion_cfg.get('IMAGE_FEATURE', {})
            in_dim = int(img_cfg.get('DIM', 384))
            stride = int(img_cfg.get('STRIDE', 14))
            scale = float(img_cfg.get('SCALE', 1.0))
            adapter_dim = int(self.fusion_cfg.get('ADAPTER_DIM', 64))
            adapter_norm = self.fusion_cfg.get('ADAPTER_NORM', 'gn')
            gn_groups = int(self.fusion_cfg.get('ADAPTER_GN_GROUPS', 8))
            mask_synthetic = bool(self.fusion_cfg.get('MASK_SYNTHETIC_REGIONS', True))

            with torch.random.fork_rng(devices=[]):
                self.image_adapter = ImageAdapter(
                    in_channels=in_dim,
                    out_channels=adapter_dim,
                    norm_type=adapter_norm,
                    gn_groups=gn_groups,
                )
                self.projector = PointImageProjector(
                    stride=stride,
                    scale=scale,
                    min_depth=0.1,
                    mask_synthetic_regions=mask_synthetic,
                )

            if hasattr(self.backbone_3d, 'set_projector'):
                self.backbone_3d.set_projector(self.projector)
            if hasattr(self.roi_head, 'set_projector'):
                self.roi_head.set_projector(self.projector)

    @staticmethod
    def _check_any_fusion_active(fusion_cfg):
        if fusion_cfg is None or not fusion_cfg.get('ENABLED', False):
            return False
        l1 = fusion_cfg.get('L1', {}).get('ENABLED', False)
        l2 = fusion_cfg.get('L2', {}).get('ENABLED', False)
        l3 = fusion_cfg.get('L3', {}).get('ENABLED', False)
        return bool(l1 or l2 or l3)

    def _load_state_dict(self, model_state_disk, *, strict=True):
        """Detect 5D spconv weight layout from non-square conv_input kernel so square kernels also transpose properly."""
        state_dict = self.state_dict()
        spconv_keys = find_all_spconv_keys(self)
        first_key = 'backbone_3d.conv_input.0.weight'
        perm_axes = None
        if first_key in model_state_disk and first_key in state_dict:
            src_shape = model_state_disk[first_key].shape
            dst_shape = state_dict[first_key].shape
            if len(src_shape) == 5 and len(dst_shape) == 5 and src_shape != dst_shape:
                for cand in ((0, 1, 2, 4, 3), (4, 0, 1, 2, 3), (3, 0, 1, 2, 4), (1, 2, 3, 4, 0), (1, 2, 3, 0, 4)):
                    if tuple(src_shape[i] for i in cand) == tuple(dst_shape):
                        perm_axes = cand
                        break

        if perm_axes is None:
            return super()._load_state_dict(model_state_disk, strict=strict)

        adapted_disk = {}
        for key, val in model_state_disk.items():
            if key in spconv_keys and val.ndim == 5:
                val = val.permute(*perm_axes).contiguous()
            adapted_disk[key] = val
        return super()._load_state_dict(adapted_disk, strict=strict)

    def forward(self, batch_dict):
        if not self.any_fusion_active:
            return super().forward(batch_dict)

        if 'image_feat' not in batch_dict:
            raise KeyError(
                "Active fusion requires 'image_feat' in batch_dict. "
                "Check DATA_CONFIG.IMAGE_FEATURE_DIR and tools/cache_image_features.py."
            )

        # Shared ImageAdapter runs ONCE per batch on (B, 384, Hf, Wf) -> (B, 64, Hf, Wf)
        batch_dict['adapted_image_feat'] = self.image_adapter(batch_dict['image_feat'])
        batch_dict['fusion_frame_keep'] = sample_frame_keep_mask(
            batch_size=batch_dict['batch_size'],
            drop_prob=float(self.fusion_cfg.get('MODALITY_DROPOUT', 0.0)),
            training=self.training,
            device=batch_dict['adapted_image_feat'].device,
        )
        batch_dict['fusion_stats'] = {}

        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()
            f_stats = batch_dict.get('fusion_stats', {})
            for key in ('l1_valid_ratio', 'l2_valid_ratio', 'l3_valid_ratio', 'l3_fg_valid_ratio'):
                if key in f_stats:
                    tb_dict[f'fusion/{key}'] = f_stats[key]

            short_map = {
                'l1_valid_ratio': 'v_l1',
                'l2_valid_ratio': 'v_l2',
                'l3_valid_ratio': 'v_l3',
                'l3_fg_valid_ratio': 'v_fg',
            }
            for src_k, dst_k in short_map.items():
                if src_k in f_stats:
                    disp_dict[dst_k] = round(f_stats[src_k], 3)

            step = int(self.global_step.item())
            if self.valid_log_interval > 0 and (step == 0 or (step + 1) % self.valid_log_interval == 0):
                parts = [f'{k}={f_stats[k]:.4f}' for k in (
                    'l1_valid_ratio', 'l2_valid_ratio', 'l3_valid_ratio', 'l3_fg_valid_ratio'
                ) if k in f_stats]
                if 'l3_fg_roi_count' in f_stats:
                    parts.append(f"fg_rois={f_stats['l3_fg_roi_count']}")
                if parts:
                    print(f'[FusionValid step={step + 1}] ' + ' '.join(parts), flush=True)

            return {'loss': loss}, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts, batch_dict
