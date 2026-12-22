# 实验 A 与 D 设计

## 目标

在 KITTI validation split 上分别量化虚拟点的物体内密度贡献（A）和 PENet 在未见稀疏 LiDAR 射线上的深度误差（D）。两项实验均不改写 `velodyne_depth`、原始点云、标注、checkpoint 或模型代码。

## 实验 A：距离分层物体内点统计

读取 `training/velodyne/<id>.bin` 与 `training/velodyne_depth/<id>.npy`。后者按最后一列来源标签将虚拟点（`==1`）和真实 LiDAR 点（`==2`）拆分。对于 val.txt 中每个 `Car` GT，转换为 LiDAR 3D box，统计 box 内的 `N_L`、`N_V`、`N_V/(N_L+1)`；按 LiDAR 平面中心距离分为 `[0,20), [20,30), [30,40), [40,50), [50,inf)` m。输出每个 GT 一行 CSV、每个距离段的均值/中位数/分位数 JSON 与三张 PNG 曲线。

这是“输入到 StVD 之前的候选 VP”分析，不能解释为几何正确性，也不把 box 内比例称为 precision。

## 实验 D：五折 masked-input held-out LiDAR

复用既有 `tools/PENet/run_masked_loo_v5a.py`。每帧将 sparse-depth anchor 以固定 seed 分为五折；每次只用其余四折构造 PENet 输入，并只在被遮挡折上评估预测相机 z 深度。先运行 3 帧、再 100 帧；结果以 `summary.json` 为准。

主要报告 `overall` 和 `30m+` 的 held-out MAE，以及 coverage；不将任何未遮挡输入位置的误差作为泛化误差。

## 路径与产物

服务器代码根目录为 `/home/litianhong/VirConv`，数据根目录为 `/mnt1/litianhong/kitti`，KITTI 训练子目录为 `/mnt1/litianhong/kitti/training`。所有新输出放在 `/home/litianhong/VirConv/output/20260908_虚拟点有效性误差验证_v01/`。
