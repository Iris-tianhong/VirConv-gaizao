"""Test 1: Project real LiDAR points (colored by depth) and GT 3D box corners onto 3 KITTI images."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from tools.fusion_tests._env_stubs import ensure_importable_for_cpu_or_uncompiled_env
ensure_importable_for_cpu_or_uncompiled_env()

from pcdet.utils import box_utils, calibration_kitti, object3d_kitti
from pcdet.utils.virtual_semantic import image_projection


BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def project_with_matrix(xyz, proj_3x4):
    hom = xyz @ proj_3x4[:, :3].T + proj_3x4[:, 3]
    depth = hom[:, 2]
    uv = hom[:, :2] / np.maximum(depth[:, None], 1e-4)
    return uv, depth


def depth_to_bgr(depths, d_min=2.0, d_max=60.0):
    norm = np.clip((depths - d_min) / (d_max - d_min), 0.0, 1.0)
    gray = np.round((1.0 - norm) * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(gray.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
    return colored


def render_frame(split_dir, frame_id, out_path):
    img_path = split_dir / 'image_2' / f'{frame_id}.png'
    lidar_path = split_dir / 'velodyne' / f'{frame_id}.bin'
    calib_path = split_dir / 'calib' / f'{frame_id}.txt'
    label_path = split_dir / 'label_2' / f'{frame_id}.txt'

    canvas = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if canvas is None:
        raise FileNotFoundError(f'Cannot read image: {img_path}')
    h, w = canvas.shape[:2]

    points = np.fromfile(str(lidar_path), dtype=np.float32).reshape(-1, 4)
    calib = calibration_kitti.Calibration(str(calib_path))
    proj = image_projection(calib)

    # Cross-check image_projection(calib) against Calibration.lidar_to_img
    uv, depth = project_with_matrix(points[:, :3], proj)
    uv_ref, depth_ref = calib.lidar_to_img(points[:, :3])
    valid = (depth > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    max_uv_diff = float(np.max(np.abs(uv[valid] - uv_ref[valid]))) if np.any(valid) else 0.0
    max_d_diff = float(np.max(np.abs(depth[valid] - depth_ref[valid]))) if np.any(valid) else 0.0
    if max_uv_diff > 1e-2 or max_d_diff > 1e-3:
        raise AssertionError(f'Projection matrix mismatch vs Calibration: uv={max_uv_diff}, d={max_d_diff}')

    uv_int = np.floor(uv[valid]).astype(np.int32)
    colors = depth_to_bgr(depth[valid])
    for (px, py), col in zip(uv_int, colors):
        cv2.circle(canvas, (int(px), int(py)), 1, (int(col[0]), int(col[1]), int(col[2])), -1)

    drawn_boxes = 0
    if label_path.is_file():
        objs = [o for o in object3d_kitti.get_objects_from_label(str(label_path)) if o.cls_type != 'DontCare']
        if objs:
            loc = np.concatenate([o.loc.reshape(1, 3) for o in objs], axis=0)
            dims = np.array([[o.l, o.h, o.w] for o in objs], dtype=np.float32)
            rots = np.array([o.ry for o in objs], dtype=np.float32)
            gt_cam = np.concatenate([loc, dims, rots[:, None]], axis=1).astype(np.float32)
            gt_lidar = box_utils.boxes3d_kitti_camera_to_lidar(gt_cam, calib)
            corners_lidar = box_utils.boxes_to_corners_3d(gt_lidar)  # (M, 8, 3)

            for obj, corners in zip(objs, corners_lidar):
                c_uv, c_depth = project_with_matrix(corners, proj)
                if not np.all(c_depth > 0.1):
                    continue
                pts_2d = np.round(c_uv).astype(np.int32)
                color = (0, 255, 0) if obj.cls_type == 'Car' else (0, 200, 255)
                for i0, i1 in BOX_EDGES:
                    cv2.line(canvas, tuple(pts_2d[i0]), tuple(pts_2d[i1]), color, 2, lineType=cv2.LINE_AA)
                for pt in pts_2d:
                    cv2.circle(canvas, tuple(pt), 3, (0, 0, 255), -1)
                drawn_boxes += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return {
        'frame_id': frame_id,
        'image_hw': (h, w),
        'total_points': int(len(points)),
        'projected_fov_points': int(valid.sum()),
        'drawn_gt_boxes': drawn_boxes,
        'max_uv_diff_vs_calib': max_uv_diff,
        'max_depth_diff_vs_calib': max_d_diff,
        'saved_png': str(out_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/kitti'))
    parser.add_argument('--frames', nargs='+', default=['000000', '000008', '000015'])
    parser.add_argument('--out-dir', type=Path, default=Path('output/fusion_tests/test_1_projection'))
    args = parser.parse_args()

    split_dir = args.data_root / 'training'
    for fid in args.frames:
        out_png = args.out_dir / f'proj_{fid}.png'
        stats = render_frame(split_dir, fid, out_png)
        print(f"[Test 1 PASS] frame={stats['frame_id']} hw={stats['image_hw']} "
              f"fov_pts={stats['projected_fov_points']}/{stats['total_points']} "
              f"gt_boxes={stats['drawn_gt_boxes']} uv_diff={stats['max_uv_diff_vs_calib']:.2e} "
              f"png={stats['saved_png']}", flush=True)


if __name__ == '__main__':
    main()
