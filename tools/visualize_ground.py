from pathlib import Path
import argparse
import numpy as np
import open3d as o3d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bin", default="E:/3D_Detection/VirConv-master/data/kitti/training/velodyne/000000.bin", help="KITTI 原始 .bin 点云")
    parser.add_argument(
        "--ground", default="E:/3D_Detection/VirConv-master/data/kitti/training/ground_patchworkpp/000000.npz", help="Patchwork++ 输出的 .npz")
    args = parser.parse_args()

    points = np.fromfile(Path(args.bin), dtype=np.float32).reshape(-1, 4)
    result = np.load(args.ground)
    ground_mask = result["ground_mask"]

    if len(points) != len(ground_mask):
        raise ValueError(
            f"点数不一致：bin 有 {len(points)} 个点，"
            f"ground_mask 有 {len(ground_mask)} 个点。"
        )

    xyz = points[:, :3]

    # 非道路点：灰色；道路点：绿色
    colors = np.full((len(xyz), 3), [0.45, 0.45, 0.45], dtype=np.float64)
    colors[ground_mask] = [0.0, 0.9, 0.1]

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    cloud.colors = o3d.utility.Vector3dVector(colors)

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=2.0)

    print(f"总点数：{len(xyz)}")
    print(f"道路点数：{ground_mask.sum()}")
    print("绿色 = 道路点；灰色 = 非道路点")
    print("鼠标左键旋转，滚轮缩放，右键平移。")

    o3d.visualization.draw_geometries(
        [cloud, axis],
        window_name="Patchwork++ Ground Segmentation",
        width=1280,
        height=800,
    )


if __name__ == "__main__":
    main()
