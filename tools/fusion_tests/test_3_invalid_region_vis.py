"""Test 3: Visualize stride=4 image_invalid_grid overlaid on RGB images when gt_sampling is enabled.

Usage:
  Real environment (Linux spconv2 server with compiled iou3d_nms):
    python -m tools.fusion_tests.test_3_invalid_region_vis --data-root /mnt1/litianhong/kitti
  Control-flow smoke test (uncompiled dev environment):
    python -m tools.fusion_tests.test_3_invalid_region_vis --data-root E:/litianhong/kitti --mock-smoke
"""
import argparse
import copy
import pickle
from pathlib import Path

import cv2
import numpy as np


def render_invalid_overlay(rgb_bgr, invalid_grid, stride, orig_boxes_lidar, pasted_boxes_lidar, proj_3x4, out_path):
    from pcdet.utils import box_utils

    h, w = rgb_bgr.shape[:2]
    # Upsample stride=4 invalid grid back to pixel resolution
    mask_up = cv2.resize(invalid_grid.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) > 0.5

    overlay = rgb_bgr.copy()
    red_tint = np.zeros_like(overlay)
    red_tint[:, :, 2] = 255
    overlay[mask_up] = cv2.addWeighted(overlay, 0.55, red_tint, 0.45, 0.0)[mask_up]

    def _draw_2d_envelopes(boxes_3d, color, label_prefix):
        if len(boxes_3d) == 0:
            return 0
        corners = box_utils.boxes_to_corners_3d(boxes_3d[:, :7])
        projected = corners @ proj_3x4[:, :3].T + proj_3x4[:, 3]
        drawn = 0
        for idx, region in enumerate(projected):
            if not np.any(region[:, 2] > 0.1):
                continue
            uv = region[:, :2] / np.maximum(region[:, 2:3], 0.1)
            x0, y0 = np.maximum(np.floor(uv.min(axis=0)), 0).astype(int)
            x1, y1 = np.minimum(np.ceil(uv.max(axis=0)), [w - 1, h - 1]).astype(int)
            if x1 >= x0 and y1 >= y0:
                cv2.rectangle(overlay, (x0, y0), (x1, y1), color, 2)
                cv2.putText(overlay, f'{label_prefix}{idx}', (x0, max(y0 - 4, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
                drawn += 1
        return drawn

    n_orig = _draw_2d_envelopes(orig_boxes_lidar, (0, 255, 0), 'GT')
    n_pasted = _draw_2d_envelopes(pasted_boxes_lidar, (0, 255, 255), 'Paste')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)
    return float(mask_up.mean()), n_orig, n_pasted


def run_invalid_region_test(data_root, out_dir, num_samples=3, mock_smoke=False, seed=666):
    if mock_smoke:
        from tools.fusion_tests._env_stubs import install_mock_compiled_ops_for_smoke
        install_mock_compiled_ops_for_smoke()
        print('[WARN] Running Test 3 in --mock-smoke mode (mocked CPU BEV IoU, control-flow verification only).', flush=True)

    from easydict import EasyDict
    from pcdet.datasets.augmentor.data_augmentor import DataAugmentor
    from pcdet.utils import box_utils, calibration_kitti, common_utils
    from pcdet.utils.virtual_semantic import PIXEL_STRIDE, image_projection

    np.random.seed(seed)
    data_root = Path(data_root)
    info_path = data_root / 'kitti_infos_train.pkl'
    with open(info_path, 'rb') as f:
        infos = pickle.load(f)

    aug_cfg = EasyDict({
        'DISABLE_AUG_LIST': ['placeholder'],
        'AUG_CONFIG_LIST': [
            {
                'NAME': 'gt_sampling',
                'USE_ROAD_PLANE': True,
                'DB_INFO_PATH': ['kitti_dbinfos_train.pkl'],
                'PREPARE': {
                    'filter_by_min_points': ['Car:5'],
                    'filter_by_difficulty': [-1],
                },
                'SAMPLE_GROUPS': ['Car:15'],
                'NUM_POINT_FEATURES': 4,
                'DATABASE_WITH_FAKELIDAR': False,
                'REMOVE_EXTRA_WIDTH': [0.0, 0.0, 0.0],
                'LIMIT_WHOLE_SCENE': False,
            }
        ],
    })

    augmentor = DataAugmentor(root_path=data_root, augmentor_configs=aug_cfg, class_names=['Car'])

    checked = 0
    for info in infos:
        if checked >= num_samples:
            break
        sample_idx = info['point_cloud']['lidar_idx']
        annos = common_utils.drop_info_with_name(copy.deepcopy(info['annos']), name='DontCare')
        if len(annos['name']) == 0:
            continue

        split_dir = data_root / 'training'
        img_bgr = cv2.imread(str(split_dir / 'image_2' / f'{sample_idx}.png'), cv2.IMREAD_COLOR)
        points = np.fromfile(str(split_dir / 'velodyne' / f'{sample_idx}.bin'), dtype=np.float32).reshape(-1, 4)
        calib = calibration_kitti.Calibration(str(split_dir / 'calib' / f'{sample_idx}.txt'))
        img_shape = np.array(img_bgr.shape[:2], dtype=np.int32)

        loc, dims, rots = annos['location'], annos['dimensions'], annos['rotation_y']
        gt_cam = np.concatenate([loc, dims, rots[..., None]], axis=1).astype(np.float32)
        gt_lidar = box_utils.boxes3d_kitti_camera_to_lidar(gt_cam, calib)
        orig_car_boxes = gt_lidar[annos['name'] == 'Car'].copy()

        proj = image_projection(calib)
        grid_shape = tuple((img_shape + PIXEL_STRIDE - 1) // PIXEL_STRIDE)
        data_dict = {
            'points': points,
            'frame_id': sample_idx,
            'calib': calib,
            'gt_names': annos['name'].copy(),
            'gt_boxes': gt_lidar.copy(),
            'ori_image_shape': img_shape.astype(np.float32),
            'calib_P': proj,
            'image_invalid_grid': np.zeros(grid_shape, dtype=np.float32),
        }

        out_dict = augmentor.forward(data_dict)
        invalid_grid = out_dict['image_invalid_grid']
        all_boxes = out_dict['gt_boxes']
        pasted_boxes = all_boxes[len(orig_car_boxes):]

        if len(pasted_boxes) == 0:
            continue

        # Verify every pasted box that projects inside the image has its cells marked 1 in image_invalid_grid
        pasted_corners = box_utils.boxes_to_corners_3d(pasted_boxes[:, :7])
        proj_corners = pasted_corners @ proj[:, :3].T + proj[:, 3]
        for b_i, reg in enumerate(proj_corners):
            if not np.any(reg[:, 2] > 0.1):
                continue
            uv = reg[:, :2] / np.maximum(reg[:, 2:3], 0.1)
            lo = np.maximum(np.floor(uv.min(axis=0)), 0)
            hi = np.minimum(np.ceil(uv.max(axis=0)), [img_shape[1] - 1, img_shape[0] - 1])
            if np.all(hi >= lo):
                x0, y0 = (lo.astype(int) // PIXEL_STRIDE)
                x1, y1 = (hi.astype(int) // PIXEL_STRIDE)
                if not np.all(invalid_grid[y0:y1 + 1, x0:x1 + 1] == 1.0):
                    raise AssertionError(f'Frame {sample_idx} pasted box {b_i} was not fully masked in image_invalid_grid')

        out_png = Path(out_dir) / f'invalid_mask_{sample_idx}.png'
        masked_ratio, n_orig, n_paste = render_invalid_overlay(
            img_bgr, invalid_grid, PIXEL_STRIDE, orig_car_boxes, pasted_boxes, proj, out_png
        )
        tag = 'MOCK-SMOKE' if mock_smoke else 'PASS'
        print(f'[Test 3 {tag}] frame={sample_idx} orig_cars={n_orig} pasted_in_fov={n_paste}/{len(pasted_boxes)} '
              f'invalid_pixel_ratio={masked_ratio:.3f} png={out_png}', flush=True)
        checked += 1

    if checked == 0:
        raise RuntimeError('No samples with pasted GT objects were checked')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/kitti'))
    parser.add_argument('--out-dir', type=Path, default=Path('output/fusion_tests/test_3_invalid_regions'))
    parser.add_argument('--num-samples', type=int, default=3)
    parser.add_argument('--mock-smoke', action='store_true',
                        help='Use mocked CPU BEV IoU for control-flow verification when native ops are unavailable')
    args = parser.parse_args()
    run_invalid_region_test(args.data_root, args.out_dir, num_samples=args.num_samples, mock_smoke=args.mock_smoke)


if __name__ == '__main__':
    main()
