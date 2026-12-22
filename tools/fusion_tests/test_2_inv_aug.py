"""Test 2: Verify inverse global augmentation accuracy (< 1e-3 m) through DataAugmentor."""
import argparse
from pathlib import Path

import numpy as np
import torch

from tools.fusion_tests._env_stubs import ensure_importable_for_cpu_or_uncompiled_env


class _AttrDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def run_inverse_aug_test(data_root=None, num_trials=20, seed=666):
    ensure_importable_for_cpu_or_uncompiled_env()
    from pcdet.datasets.augmentor.data_augmentor import DataAugmentor
    from pcdet.utils.aug_utils import invert_lidar_aug_numpy, invert_lidar_aug_torch

    rng = np.random.RandomState(seed)
    np.random.seed(seed)

    # Test both augmentation orders:
    # Order A: official OpenPCDet voxel_rcnn_car.yaml (flip -> rotation -> scaling)
    # Order B: VirConv-T.yaml (rotation -> flip -> scaling -> local_trans)
    orders = {
        'official_flip_rot_scale': [
            _AttrDict({'NAME': 'random_world_flip', 'ALONG_AXIS_LIST': ['x']}),
            _AttrDict({'NAME': 'random_world_rotation', 'WORLD_ROT_ANGLE': [-0.78539816, 0.78539816]}),
            _AttrDict({'NAME': 'random_world_scaling', 'WORLD_SCALE_RANGE': [0.95, 1.05]}),
        ],
        'virconv_rot_flip_scale_trans': [
            _AttrDict({'NAME': 'random_world_rotation', 'WORLD_ROT_ANGLE': [-0.78539816, 0.78539816]}),
            _AttrDict({'NAME': 'random_world_flip', 'ALONG_AXIS_LIST': ['x']}),
            _AttrDict({'NAME': 'random_world_scaling', 'WORLD_SCALE_RANGE': [0.95, 1.05]}),
            _AttrDict({'NAME': 'random_local_trans', 'TRANSLATION_STD': [1.0, 1.0, 0.2]}),
        ],
    }

    sample_points = None
    if data_root is not None:
        vel_file = Path(data_root) / 'training' / 'velodyne' / '000000.bin'
        if vel_file.is_file():
            sample_points = np.fromfile(str(vel_file), dtype=np.float32).reshape(-1, 4)

    max_err_np = 0.0
    max_err_torch = 0.0
    max_np_vs_torch = 0.0

    for order_name, aug_list in orders.items():
        cfg = _AttrDict({'DISABLE_AUG_LIST': ['gt_sampling'], 'AUG_CONFIG_LIST': aug_list})
        augmentor = DataAugmentor(root_path=Path('.'), augmentor_configs=cfg, class_names=['Car'])

        for t in range(num_trials):
            if sample_points is not None and t == 0:
                raw_pts = sample_points.copy()
            else:
                xyz = rng.uniform(low=[0.0, -40.0, -3.0], high=[70.4, 40.0, 1.0], size=(4096, 3)).astype(np.float32)
                inten = rng.uniform(0.0, 1.0, size=(4096, 1)).astype(np.float32)
                raw_pts = np.hstack([xyz, inten])

            # Append original xyz columns (cols 4:7) so they travel untouched with any row reordering
            pts_with_orig = np.hstack([raw_pts, raw_pts[:, :3].copy()])
            gt_boxes = np.array([[15.0, 2.0, -1.0, 3.9, 1.6, 1.56, 0.3]], dtype=np.float32)

            data_dict = {
                'points': pts_with_orig,
                'gt_boxes': gt_boxes,
                'gt_names': np.array(['Car']),
                'fusion_aug_param': np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
                'fusion_aug_translation': np.zeros(3, dtype=np.float32),
            }
            out_dict = augmentor.forward(data_dict)

            aug_xyz = out_dict['points'][:, :3]
            orig_xyz = out_dict['points'][:, 4:7]
            f_aug = out_dict['fusion_aug_param']
            f_trans = out_dict['fusion_aug_translation']

            rec_np = invert_lidar_aug_numpy(aug_xyz, aug_param=f_aug, translation=f_trans)

            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            aug_xyz_t = torch.from_numpy(aug_xyz).to(device)
            b_idx_t = torch.zeros((aug_xyz.shape[0],), dtype=torch.long, device=device)
            f_aug_t = torch.from_numpy(f_aug[None, :]).to(device)
            f_trans_t = torch.from_numpy(f_trans[None, :]).to(device)
            rec_torch = invert_lidar_aug_torch(aug_xyz_t, b_idx_t, aug_param=f_aug_t, translation=f_trans_t).cpu().numpy()

            err_np = float(np.max(np.abs(rec_np - orig_xyz)))
            err_torch = float(np.max(np.abs(rec_torch - orig_xyz)))
            diff_nt = float(np.max(np.abs(rec_np - rec_torch)))

            max_err_np = max(max_err_np, err_np)
            max_err_torch = max(max_err_torch, err_torch)
            max_np_vs_torch = max(max_np_vs_torch, diff_nt)

            if err_np >= 1e-3 or err_torch >= 1e-3:
                raise AssertionError(
                    f'[{order_name} trial {t}] Inverse aug error exceeded 1e-3 m: '
                    f'np={err_np:.3e}, torch={err_torch:.3e}'
                )

    print(f'[Test 2 PASS] trials_per_order={num_trials} '
          f'max_err_numpy={max_err_np:.3e} m, max_err_torch={max_err_torch:.3e} m, '
          f'max_numpy_vs_torch={max_np_vs_torch:.3e} m (threshold < 1.0e-3 m)', flush=True)
    return max_err_np, max_err_torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/kitti'))
    parser.add_argument('--trials', type=int, default=20)
    args = parser.parse_args()
    run_inverse_aug_test(data_root=args.data_root, num_trials=args.trials)


if __name__ == '__main__':
    main()
