"""Test 5: Zero-initialization equivalence between E0 (baseline) and E7 (L1+L2+L3 active).

Loads the exact same E0 checkpoint into both E0 and E7 (where E7's new adapter & fusion blocks
are randomly initialized with W2 weight/bias == 0), runs eval-mode inference on the same input,
verifies L1/L2/L3 branches actually execute with valid_ratio > 0, and asserts RPN + RCNN outputs
have max absolute difference < 1e-5.

Usage:
  Real environment (Linux spconv2 server):
    python -m tools.fusion_tests.test_5_zero_init_equiv --data-root /mnt1/litianhong/kitti \
        --ckpt pretrained/voxel_rcnn_car_84.54.pth
  Control-flow smoke test (uncompiled dev environment):
    python -m tools.fusion_tests.test_5_zero_init_equiv --data-root E:/litianhong/kitti \
        --ckpt pretrained/voxel_rcnn_car_84.54.pth --mock-smoke
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch


def _clone_batch_for_model(batch):
    cloned = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            cloned[k] = v.clone()
        elif isinstance(v, np.ndarray):
            cloned[k] = v.copy()
        elif isinstance(v, list):
            cloned[k] = list(v)
        else:
            cloned[k] = copy.deepcopy(v)
    return cloned


@torch.no_grad()
def run_zero_init_equivalence(data_root, ckpt_path, feat_root=None, mock_smoke=False):
    if mock_smoke:
        from tools.fusion_tests._env_stubs import install_mock_compiled_ops_for_smoke
        install_mock_compiled_ops_for_smoke()
        print('[WARN] Running Test 5 in --mock-smoke mode (mocked spconv/ops, control-flow verification only).', flush=True)

    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset_fusion import KittiDatasetFusion
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils

    logger = common_utils.create_logger()
    cfg_e0 = cfg_from_yaml_file('tools/cfgs/models/kitti/fusion/E0_baseline.yaml', EasyDict())
    cfg_e7 = cfg_from_yaml_file('tools/cfgs/models/kitti/fusion/E7_L1_L2_L3.yaml', EasyDict())

    data_root = Path(data_root)
    ds = KittiDatasetFusion(cfg_e0.DATA_CONFIG, cfg_e0.CLASS_NAMES, training=False, root_path=data_root, logger=logger)
    if len(ds) == 0:
        raise RuntimeError(f'Empty validation dataset under {data_root}')

    # Build a 2-frame batch; attach real cached DINOv2 features if available, else non-zero random features
    samples = []
    for idx in range(min(2, len(ds))):
        sample = ds[idx]
        fid = sample['frame_id']
        img_h, img_w = int(sample['ori_image_shape'][0]), int(sample['ori_image_shape'][1])
        hf = int(np.ceil(img_h / 14.0))
        wf = int(np.ceil(img_w / 14.0))

        npy_candidates = []
        if feat_root is not None:
            npy_candidates.append(Path(feat_root) / 'training' / 'image_feat_dinov2_vits14_s1.0' / f'{fid}.npy')
        npy_candidates.append(data_root / 'training' / 'image_feat_dinov2_vits14_s1.0' / f'{fid}.npy')

        loaded_feat = None
        for cand in npy_candidates:
            if cand.is_file():
                loaded_feat = np.load(str(cand)).astype(np.float16)
                break
        if loaded_feat is None:
            rng = np.random.RandomState(100 + idx)
            loaded_feat = rng.randn(384, hf, wf).astype(np.float16)
        sample['image_feat'] = loaded_feat
        samples.append(sample)

    batch_base = ds.collate_batch(samples)
    load_data_to_gpu(batch_base)

    common_utils.set_random_seed(666)
    model_e0 = build_network(model_cfg=cfg_e0.MODEL, num_class=len(cfg_e0.CLASS_NAMES), dataset=ds)
    model_e0.load_params_from_file(filename=str(ckpt_path), logger=logger, to_cpu=False)
    model_e0.cuda().eval()

    common_utils.set_random_seed(1234)  # Different seed for E7's new adapter/W1 weights to prove W2=0 guarantees equivalence
    model_e7 = build_network(model_cfg=cfg_e7.MODEL, num_class=len(cfg_e7.CLASS_NAMES), dataset=ds)
    model_e7.load_params_from_file(filename=str(ckpt_path), logger=logger, to_cpu=False)
    model_e7.cuda().eval()

    # Verify E7 actually has L1, L2, L3 active and W2 weights/biases are zero
    assert model_e7.any_fusion_active, 'Expected E7 fusion to be active'
    assert model_e7.backbone_3d.fusion_l1 is not None
    assert model_e7.backbone_3d.fusion_l2 is not None and 'x_conv4' in model_e7.backbone_3d.fusion_l2
    assert model_e7.roi_head.fusion_l3 is not None
    for name, blk in [
        ('L1', model_e7.backbone_3d.fusion_l1),
        ('L2', model_e7.backbone_3d.fusion_l2['x_conv4']),
        ('L3', model_e7.roi_head.fusion_l3),
    ]:
        assert torch.all(blk.operator.w2.weight == 0) and torch.all(blk.operator.w2.bias == 0), f'{name} W2 not zero'
        assert not torch.all(blk.operator.w1.weight == 0), f'{name} W1 should be randomly initialized, not zero'

    batch_e0 = _clone_batch_for_model(batch_base)
    batch_e7 = _clone_batch_for_model(batch_base)

    preds_e0, _, out_e0 = model_e0(batch_e0)
    preds_e7, _, out_e7 = model_e7(batch_e7)

    # Confirm E7 fusion path actually ran and projected valid points
    f_stats = out_e7.get('fusion_stats', {})
    for k in ('l1_valid_ratio', 'l2_valid_ratio', 'l3_valid_ratio'):
        if k not in f_stats or f_stats[k] <= 0.0:
            raise AssertionError(f'Expected {k} > 0 in E7 forward pass, got {f_stats}')
    assert out_e7['adapted_image_feat'].abs().max().item() > 0.0

    diffs = {
        'rpn_cls_preds': float((model_e0.dense_head.forward_ret_dict['cls_preds']
                                - model_e7.dense_head.forward_ret_dict['cls_preds']).abs().max().item()),
        'rpn_box_preds': float((model_e0.dense_head.forward_ret_dict['box_preds']
                                - model_e7.dense_head.forward_ret_dict['box_preds']).abs().max().item()),
        'rois': float((out_e0['rois'] - out_e7['rois']).abs().max().item()),
        'rcnn_batch_cls_preds': float((out_e0['batch_cls_preds'] - out_e7['batch_cls_preds']).abs().max().item()),
        'rcnn_batch_box_preds': float((out_e0['batch_box_preds'] - out_e7['batch_box_preds']).abs().max().item()),
    }

    max_post_diff = 0.0
    for p0, p7 in zip(preds_e0, preds_e7):
        assert p0['pred_boxes'].shape == p7['pred_boxes'].shape
        if p0['pred_boxes'].numel() > 0:
            max_post_diff = max(max_post_diff, float((p0['pred_boxes'] - p7['pred_boxes']).abs().max().item()))
            max_post_diff = max(max_post_diff, float((p0['pred_scores'] - p7['pred_scores']).abs().max().item()))
    diffs['post_pred_boxes_scores'] = max_post_diff

    max_diff = max(diffs.values())
    if max_diff >= 1e-5:
        raise AssertionError(f'Zero-init equivalence failed: max_diff={max_diff:.3e} >= 1e-5, details={diffs}')

    tag = 'MOCK-SMOKE' if mock_smoke else 'PASS'
    print(f'[Test 5 {tag}] max_abs_diff={max_diff:.3e} (< 1e-5) | valid_ratios={f_stats} | details={diffs}', flush=True)
    return diffs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/kitti'))
    parser.add_argument('--ckpt', type=Path, default=Path('pretrained/voxel_rcnn_car_84.54.pth'))
    parser.add_argument('--feat-root', type=Path, default=Path('output/fusion_tests/cache_smoke'))
    parser.add_argument('--mock-smoke', action='store_true',
                        help='Use mocked spconv/ops for control-flow verification when native ops are unavailable')
    args = parser.parse_args()
    run_zero_init_equivalence(args.data_root, args.ckpt, feat_root=args.feat_root, mock_smoke=args.mock_smoke)


if __name__ == '__main__':
    main()
