from pathlib import Path
import argparse
import numpy as np
import pypatchworkpp


def read_kitti_bin(path: Path) -> np.ndarray:
    points = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    return points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--velodyne-dir", default="E:/3D_Detection/VirConv-master/data/kitti/training/velodyne", help="KITTI velodyne 数据目录")
    parser.add_argument(
        "--out-dir", default="E:/3D_Detection/VirConv-master/data/kitti/training/ground_patchworkpp", help="输出目录")
    args = parser.parse_args()

    velodyne_dir = Path(args.velodyne_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # KITTI HDL-64E 的 LiDAR 离地高度；官方使用/推荐 1.723 m
    params = pypatchworkpp.Parameters()
    params.sensor_height = 1.723
    params.uprightness_thr = 0.707  # KITTI 结构化道路的建议起点
    params.min_range = 2.7
    params.max_range = 80.0
    params.verbose = False

    patchwork = pypatchworkpp.patchworkpp(params)
    bin_files = sorted(velodyne_dir.glob("*.bin"))
    if args.max_frames is not None:
        bin_files = bin_files[:args.max_frames]

    if not bin_files:
        raise FileNotFoundError(f"未找到 .bin 文件：{velodyne_dir}")

    for i, bin_path in enumerate(bin_files, start=1):
        points = read_kitti_bin(bin_path)

        patchwork.estimateGround(points)
        ground_idx = np.asarray(
            patchwork.getGroundIndices(), dtype=np.int64
        ).reshape(-1)

        if ground_idx.size > 0:
            if ground_idx.min() < 0 or ground_idx.max() >= len(points):
                raise RuntimeError(f"{bin_path.name} 的 ground index 越界")

        ground_mask = np.zeros(len(points), dtype=np.bool_)
        ground_mask[ground_idx] = True

        # centers/normals 是局部道路块的中心与法向，可供后续坡度/道路高度建模
        centers = np.asarray(patchwork.getCenters(), dtype=np.float32)
        normals = np.asarray(patchwork.getNormals(), dtype=np.float32)

        np.savez_compressed(
            out_dir / f"{bin_path.stem}.npz",
            ground_mask=ground_mask,
            ground_idx=ground_idx,
            centers=centers,
            normals=normals,
        )

        print(
            f"[{i:>5}/{len(bin_files)}] {bin_path.name} | "
            f"points={len(points):>6}, ground={ground_mask.sum():>6}"
        )


if __name__ == "__main__":
    main()
