"""VirConv-T 3D sparse encoder replacement backbones (Seed 666 protocol).

- `VirConv8xEncBase`:
    Original VirConv-T real + MM architecture with a unified per-transform
    real-point forward path (`_forward_real_single_view`) used in both training
    and inference (preventing X-axis TTA concatenation seam bleed and boundary
    drop at x=0 while leaving legacy `VirConv8x` untouched).
- `VirConv8xEncE3`:
    ENC_E3 (LSK3DNet `SparseBasicBlock` k=5 in S2, k=7 in S3 + LitePT
    `PointROPEAttention` Block x1 in S3 [patch=64] and Block x2 in S4
    [patch=128, alternating z / z-trans], shared 64->96->64 stage projections).
    Also supports single-factor switches `USE_LSK` and `USE_LITEPT` for
    `E3_LSK` / `E3_PT` winner ablations via independent YAML configs.
"""

from functools import partial
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from ....datasets.augmentor.X_transform import X_TRANS
from ....utils.spconv_utils import spconv
from ..spconv_backbone import NRConvBlock, layer_voxel_discard, post_act_block
from .litept_blocks import LitePTStageAdapter
from .lsk3d_blocks import LSK3DSparseBasicBlock


class VirConv8xEncBase(nn.Module):
    """Unified per-transform VirConv-T 3D backbone base class."""

    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.x_trans_train = X_TRANS()

        self.return_num_features_as_dict = model_cfg.RETURN_NUM_FEATURES_AS_DICT
        self.out_features = model_cfg.OUT_FEATURES
        self.layer_discard_rate = model_cfg.LAYER_DISCARD_RATE
        self.per_transform_inference = bool(model_cfg.get("PER_TRANSFORM_INFERENCE", True))
        self.fix_layer_voxel_discard = bool(model_cfg.get("FIX_LAYER_VOXEL_DISCARD_SPCONV2", False))

        num_filters = list(model_cfg.NUM_FILTERS)
        self.num_filters = num_filters
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        self.norm_fn = norm_fn

        self.sparse_shape = grid_size[::-1] + [1, 0, 0]

        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(
                input_channels, num_filters[0], 3, padding=1, bias=False, indice_key="subm1"
            ),
            norm_fn(num_filters[0]),
            nn.ReLU(),
        )
        self._build_real_stages(num_filters, norm_fn)

        last_pad = self.model_cfg.get("last_pad", 0)
        self.conv_out = spconv.SparseSequential(
            spconv.SparseConv3d(
                num_filters[3],
                self.out_features,
                (3, 1, 1),
                stride=(2, 1, 1),
                padding=last_pad,
                bias=False,
                indice_key="spconv_down2",
            ),
            norm_fn(self.out_features),
            nn.ReLU(),
        )

        if self.model_cfg.get("MM", False):
            self.vir_conv1 = NRConvBlock(
                input_channels, num_filters[0], stride=1, indice_key="vir1"
            )
            self.vir_conv2 = NRConvBlock(
                num_filters[0], num_filters[1], stride=2, indice_key="vir2"
            )
            self.vir_conv3 = NRConvBlock(
                num_filters[1], num_filters[2], stride=2, indice_key="vir3"
            )
            self.vir_conv4 = NRConvBlock(
                num_filters[2], num_filters[3], stride=2, padding=(0, 1, 1), indice_key="vir4"
            )

        self.num_point_features = self.out_features
        if self.return_num_features_as_dict:
            self.num_point_features = {
                "x_conv1": num_filters[0],
                "x_conv2": num_filters[1],
                "x_conv3": num_filters[2],
                "x_conv4": num_filters[3],
            }

    def _build_real_stages(self, num_filters, norm_fn) -> None:
        block = post_act_block
        self.conv1 = spconv.SparseSequential(
            block(num_filters[0], num_filters[0], 3, norm_fn=norm_fn, padding=1, indice_key="subm1"),
        )
        self.conv2 = spconv.SparseSequential(
            block(
                num_filters[0],
                num_filters[1],
                3,
                norm_fn=norm_fn,
                stride=2,
                padding=1,
                indice_key="spconv2",
                conv_type="spconv",
            ),
            block(num_filters[1], num_filters[1], 3, norm_fn=norm_fn, padding=1, indice_key="subm2"),
            block(num_filters[1], num_filters[1], 3, norm_fn=norm_fn, padding=1, indice_key="subm2"),
        )
        self.conv3 = spconv.SparseSequential(
            block(
                num_filters[1],
                num_filters[2],
                3,
                norm_fn=norm_fn,
                stride=2,
                padding=1,
                indice_key="spconv3",
                conv_type="spconv",
            ),
            block(num_filters[2], num_filters[2], 3, norm_fn=norm_fn, padding=1, indice_key="subm3"),
            block(num_filters[2], num_filters[2], 3, norm_fn=norm_fn, padding=1, indice_key="subm3"),
        )
        self.conv4 = spconv.SparseSequential(
            block(
                num_filters[2],
                num_filters[3],
                3,
                norm_fn=norm_fn,
                stride=2,
                padding=(0, 1, 1),
                indice_key="spconv4",
                conv_type="spconv",
            ),
            block(num_filters[3], num_filters[3], 3, norm_fn=norm_fn, padding=1, indice_key="subm4"),
            block(num_filters[3], num_filters[3], 3, norm_fn=norm_fn, padding=1, indice_key="subm4"),
        )

    def _forward_real_single_view(self, input_sp_tensor) -> Tuple[Any, Dict[str, Any]]:
        """Shared real-point encoder path used identically by training and inference."""
        x = self.conv_input(input_sp_tensor)
        x_conv1 = self.conv1(x)
        x_conv2 = self.conv2(x_conv1)
        x_conv3 = self.conv3(x_conv2)
        x_conv4 = self.conv4(x_conv3)
        out = self.conv_out(x_conv4)
        ms_feats = {
            "x_conv1": x_conv1,
            "x_conv2": x_conv2,
            "x_conv3": x_conv3,
            "x_conv4": x_conv4,
        }
        return out, ms_feats

    def _apply_mm_discard(self, sp_tensor):
        if not self.training or self.layer_discard_rate == 0:
            return sp_tensor
        if not self.fix_layer_voxel_discard:
            # Exact upstream VirConv8x behavior for controlled baseline parity (§4.6).
            layer_voxel_discard(sp_tensor, self.layer_discard_rate)
            return sp_tensor
        import numpy as np
        from ....utils.spconv_utils import replace_feature

        n = sp_tensor.features.shape[0]
        keep = int(n * (1.0 - self.layer_discard_rate))
        perm = torch.from_numpy(np.random.permutation(n)[:keep]).to(sp_tensor.features.device)
        out = replace_feature(sp_tensor, sp_tensor.features[perm])
        out.indices = sp_tensor.indices[perm]
        return out

    def decompose_tensor(self, tensor, i, batch_size):
        input_shape = tensor.spatial_shape[2]
        begin_shape_ids = i * (input_shape // 4)
        end_shape_ids = (i + 1) * (input_shape // 4)
        x_features = tensor.features
        x_coords = tensor.indices
        mask = (begin_shape_ids < x_coords[:, 3]) & (x_coords[:, 3] < end_shape_ids)
        this_feat = x_features[mask]
        this_coords = x_coords[mask].clone()
        this_coords[:, 3] -= i * (input_shape // 4)
        this_shape = [tensor.spatial_shape[0], tensor.spatial_shape[1], tensor.spatial_shape[2] // 4]
        return spconv.SparseConvTensor(
            features=this_feat,
            indices=this_coords.int(),
            spatial_shape=this_shape,
            batch_size=batch_size,
        )

    def forward(self, batch_dict):
        if "transform_param" in batch_dict:
            rot_num = batch_dict["transform_param"].shape[1]
        else:
            rot_num = 1

        batch_size = batch_dict["batch_size"]

        if self.training or self.per_transform_inference:
            for i in range(rot_num):
                rot_num_id = "" if i == 0 else str(i)
                voxel_features = batch_dict["voxel_features" + rot_num_id]
                voxel_coords = batch_dict["voxel_coords" + rot_num_id]

                input_sp_tensor = spconv.SparseConvTensor(
                    features=voxel_features,
                    indices=voxel_coords.int(),
                    spatial_shape=self.sparse_shape,
                    batch_size=batch_size,
                )
                out, ms_feats = self._forward_real_single_view(input_sp_tensor)
                if not self.training:
                    ms_feats = {
                        "x_conv1": None,
                        "x_conv2": None,
                        "x_conv3": ms_feats["x_conv3"],
                        "x_conv4": ms_feats["x_conv4"],
                    }
                batch_dict.update(
                    {
                        "encoded_spconv_tensor" + rot_num_id: out,
                        "encoded_spconv_tensor_stride" + rot_num_id: 8,
                        "multi_scale_3d_features" + rot_num_id: ms_feats,
                        "multi_scale_3d_strides" + rot_num_id: {
                            "x_conv1": 1,
                            "x_conv2": 2,
                            "x_conv3": 4,
                            "x_conv4": 8,
                        },
                    }
                )
        else:
            all_lidar_feat = []
            all_lidar_coords = []
            new_shape = [self.sparse_shape[0], self.sparse_shape[1], self.sparse_shape[2] * 4]
            for i in range(rot_num):
                rot_num_id = "" if i == 0 else str(i)
                voxel_features = batch_dict["voxel_features" + rot_num_id]
                voxel_coords = batch_dict["voxel_coords" + rot_num_id]
                all_lidar_feat.append(voxel_features)
                new_coord = voxel_coords.clone()
                new_coord[:, 3] += i * self.sparse_shape[2]
                all_lidar_coords.append(new_coord)

            input_sp_tensor = spconv.SparseConvTensor(
                features=torch.cat(all_lidar_feat, 0),
                indices=torch.cat(all_lidar_coords, 0).int(),
                spatial_shape=new_shape,
                batch_size=batch_size,
            )
            out, ms_feats = self._forward_real_single_view(input_sp_tensor)
            for i in range(rot_num):
                rot_num_id = "" if i == 0 else str(i)
                batch_dict.update(
                    {
                        "encoded_spconv_tensor" + rot_num_id: self.decompose_tensor(out, i, batch_size),
                        "encoded_spconv_tensor_stride" + rot_num_id: 8,
                        "multi_scale_3d_features" + rot_num_id: {
                            "x_conv1": None,
                            "x_conv2": None,
                            "x_conv3": self.decompose_tensor(ms_feats["x_conv3"], i, batch_size),
                            "x_conv4": self.decompose_tensor(ms_feats["x_conv4"], i, batch_size),
                        },
                        "multi_scale_3d_strides" + rot_num_id: {
                            "x_conv1": 1,
                            "x_conv2": 2,
                            "x_conv3": 4,
                            "x_conv4": 8,
                        },
                    }
                )

        if self.model_cfg.get("MM", False):
            for i in range(rot_num):
                rot_num_id = "" if i == 0 else str(i)
                newvoxel_features = batch_dict["voxel_features_mm" + rot_num_id]
                newvoxel_coords = batch_dict["voxel_coords_mm" + rot_num_id]

                newinput_sp_tensor = spconv.SparseConvTensor(
                    features=newvoxel_features,
                    indices=newvoxel_coords.int(),
                    spatial_shape=self.sparse_shape,
                    batch_size=batch_size,
                )
                newinput_sp_tensor = self._apply_mm_discard(newinput_sp_tensor)

                calib = batch_dict["calib"]
                trans_param = batch_dict.get("aug_param", None)
                if "transform_param" in batch_dict:
                    trans_param = batch_dict["transform_param"][:, i, :]

                newx_conv1 = self.vir_conv1(
                    newinput_sp_tensor, batch_size, calib, 1, self.x_trans_train, trans_param
                )
                newx_conv1 = self._apply_mm_discard(newx_conv1)

                newx_conv2 = self.vir_conv2(
                    newx_conv1, batch_size, calib, 2, self.x_trans_train, trans_param
                )
                newx_conv2 = self._apply_mm_discard(newx_conv2)

                newx_conv3 = self.vir_conv3(
                    newx_conv2, batch_size, calib, 4, self.x_trans_train, trans_param
                )
                newx_conv3 = self._apply_mm_discard(newx_conv3)

                newx_conv4 = self.vir_conv4(
                    newx_conv3, batch_size, calib, 8, self.x_trans_train, trans_param
                )

                batch_dict.update(
                    {
                        "encoded_spconv_tensor_stride_mm" + rot_num_id: 8,
                        "multi_scale_3d_features_mm" + rot_num_id: {
                            "x_conv1": newx_conv1,
                            "x_conv2": newx_conv2,
                            "x_conv3": newx_conv3,
                            "x_conv4": newx_conv4,
                        },
                        "multi_scale_3d_strides" + rot_num_id: {
                            "x_conv1": 1,
                            "x_conv2": 2,
                            "x_conv3": 4,
                            "x_conv4": 8,
                        },
                    }
                )

        return batch_dict


class VirConv8xEncE3(VirConv8xEncBase):
    """ENC_E3: LSK3DNet Large-Kernel SparseBasicBlock + LitePT PointROPEAttention.

    Stage table (§5 ENC_E3):
      - S1 (stride 1, 16 ch): original conv1
      - S2 (stride 2, 32 ch): original spconv2 downsample + LSK3DNet SparseBasicBlock (k=5)
      - S3 (stride 4, 64 ch): original spconv3 downsample + LSK3DNet SparseBasicBlock (k=7) + LitePT Block x1 (patch=64)
      - S4 (stride 8, 64 ch): original spconv4 downsample + LitePT Block x2 (patch=128, orders=('z', 'z-trans'))
    """

    def _build_real_stages(self, num_filters, norm_fn) -> None:
        cfg = self.model_cfg
        block = post_act_block

        self.use_lsk = bool(cfg.get("USE_LSK", True))
        self.use_litept = bool(cfg.get("USE_LITEPT", True))

        s2_k = int(cfg.get("S2_LARGE_KERNEL", 5))
        s3_k = int(cfg.get("S3_LARGE_KERNEL", 7))

        attn_dim = int(cfg.get("LITEPT_DIM", 96))
        num_heads = int(cfg.get("LITEPT_HEADS", 4))
        mlp_ratio = float(cfg.get("LITEPT_MLP_RATIO", 2.0))
        rope_freq = float(cfg.get("LITEPT_ROPE_FREQ", 100.0))
        s3_patch = int(cfg.get("LITEPT_S3_PATCH", 64))
        s4_patch = int(cfg.get("LITEPT_S4_PATCH", 128))
        s3_orders = tuple(cfg.get("LITEPT_S3_ORDERS", ["z"]))
        s4_orders = tuple(cfg.get("LITEPT_S4_ORDERS", ["z", "z-trans"]))
        drop_path = float(cfg.get("LITEPT_DROP_PATH", 0.1))
        attn_drop = float(cfg.get("LITEPT_ATTN_DROP", 0.0))
        proj_drop = float(cfg.get("LITEPT_PROJ_DROP", 0.0))
        shuffle_orders = bool(cfg.get("LITEPT_SHUFFLE_ORDERS", False))
        attn_backend = str(cfg.get("LITEPT_ATTN_BACKEND", "auto"))

        # S1: Unchanged
        self.conv1 = spconv.SparseSequential(
            block(num_filters[0], num_filters[0], 3, norm_fn=norm_fn, padding=1, indice_key="subm1"),
        )

        # S2: Keep stride-2 entry conv, replace same-resolution block
        self.s2_down = block(
            num_filters[0],
            num_filters[1],
            3,
            norm_fn=norm_fn,
            stride=2,
            padding=1,
            indice_key="spconv2",
            conv_type="spconv",
        )
        if self.use_lsk:
            self.s2_block = LSK3DSparseBasicBlock(
                large_kernel=s2_k,
                in_channels=num_filters[1],
                out_channels=num_filters[1],
                indice_key="e3_lsk_s2",
                norm_fn=norm_fn,
            )
        else:
            self.s2_block = spconv.SparseSequential(
                block(num_filters[1], num_filters[1], 3, norm_fn=norm_fn, padding=1, indice_key="subm2"),
                block(num_filters[1], num_filters[1], 3, norm_fn=norm_fn, padding=1, indice_key="subm2"),
            )

        # S3: Keep stride-2 entry conv -> LSK SparseBasicBlock(k=7) -> LitePT Block x1
        self.s3_down = block(
            num_filters[1],
            num_filters[2],
            3,
            norm_fn=norm_fn,
            stride=2,
            padding=1,
            indice_key="spconv3",
            conv_type="spconv",
        )
        if self.use_lsk:
            self.s3_block = LSK3DSparseBasicBlock(
                large_kernel=s3_k,
                in_channels=num_filters[2],
                out_channels=num_filters[2],
                indice_key="e3_lsk_s3",
                norm_fn=norm_fn,
            )
        else:
            self.s3_block = spconv.SparseSequential(
                block(num_filters[2], num_filters[2], 3, norm_fn=norm_fn, padding=1, indice_key="subm3"),
                block(num_filters[2], num_filters[2], 3, norm_fn=norm_fn, padding=1, indice_key="subm3"),
            )

        total_pt_blocks = 3 if self.use_litept else 0
        dp_schedule = (
            [x.item() for x in torch.linspace(0.0, drop_path, total_pt_blocks)]
            if total_pt_blocks > 0
            else [0.0, 0.0, 0.0]
        )

        if self.use_litept:
            self.s3_litept = LitePTStageAdapter(
                in_channels=num_filters[2],
                attn_channels=attn_dim,
                num_blocks=1,
                num_heads=num_heads,
                patch_size=s3_patch,
                mlp_ratio=mlp_ratio,
                rope_freq=rope_freq,
                orders=s3_orders,
                drop_path=[dp_schedule[0]],
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                shuffle_orders=shuffle_orders,
                attn_backend=attn_backend,
                stage_tag="s3",
            )
        else:
            self.s3_litept = None

        # S4: Keep stride-2 entry conv (with padding=(0,1,1)), replace SubMConv pair with LitePT Block x2
        self.s4_down = block(
            num_filters[2],
            num_filters[3],
            3,
            norm_fn=norm_fn,
            stride=2,
            padding=(0, 1, 1),
            indice_key="spconv4",
            conv_type="spconv",
        )
        if self.use_litept:
            self.s4_litept = LitePTStageAdapter(
                in_channels=num_filters[3],
                attn_channels=attn_dim,
                num_blocks=2,
                num_heads=num_heads,
                patch_size=s4_patch,
                mlp_ratio=mlp_ratio,
                rope_freq=rope_freq,
                orders=s4_orders,
                drop_path=dp_schedule[1:3],
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                shuffle_orders=shuffle_orders,
                attn_backend=attn_backend,
                stage_tag="s4",
            )
            self.s4_fallback_conv = None
        else:
            self.s4_litept = None
            self.s4_fallback_conv = spconv.SparseSequential(
                block(num_filters[3], num_filters[3], 3, norm_fn=norm_fn, padding=1, indice_key="subm4"),
                block(num_filters[3], num_filters[3], 3, norm_fn=norm_fn, padding=1, indice_key="subm4"),
            )

    def _forward_real_single_view(self, input_sp_tensor) -> Tuple[Any, Dict[str, Any]]:
        x = self.conv_input(input_sp_tensor)
        x_conv1 = self.conv1(x)

        x_conv2 = self.s2_down(x_conv1)
        x_conv2 = self.s2_block(x_conv2)

        x_conv3 = self.s3_down(x_conv2)
        x_conv3 = self.s3_block(x_conv3)
        if self.s3_litept is not None:
            x_conv3 = self.s3_litept(x_conv3)

        x_conv4 = self.s4_down(x_conv3)
        if self.s4_litept is not None:
            x_conv4 = self.s4_litept(x_conv4)
        else:
            x_conv4 = self.s4_fallback_conv(x_conv4)

        out = self.conv_out(x_conv4)
        ms_feats = {
            "x_conv1": x_conv1,
            "x_conv2": x_conv2,
            "x_conv3": x_conv3,
            "x_conv4": x_conv4,
        }
        return out, ms_feats
