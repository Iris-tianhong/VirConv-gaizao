# V7：道路线索零训练筛查

目的：先回答“道路线索能否识别 Fusion 伤害 XY 的目标”，再决定是否修改网络。此实验只读已有导出与 KITTI 数据，不修改模型、配置或 checkpoint。

## 预注册定义

- 每个 `(frame, GT)` 仅保留 Fusion 推理分数最高的 matched proposal，避免重复 proposal 夸大样本量。
- `xy_gain = IoU(P-XY) - IoU(Fusion)`。
- 默认 `xy_gain > 0.005` 为 Fusion-harmed，`xy_gain < -0.005` 为 Fusion-beneficial，中间样本只作为 neutral 留在逐目标表中。
- 主道路特征在代码的 `PRIMARY_ROAD_FEATURES` 中固定。只使用 gate 前可获得的 initial proposal，Fusion/P 输出残差仅作诊断，避免时序泄漏。
- 总体与 0–15、15–30、30–45、45m+ 分层都报告 SMD 和单特征 AUC。
- 主标签阈值固定为 0.005，同时报告 0.01、0.03 的严重伤害敏感性分析。

`direction_free_auc >= 0.57` 只标记为“值得继续”，不是有效性结论。至少需要两个 seed 的方向一致，并确认远距收益不是由少数场景驱动，才进入训练 gate。

## 运行

先检查导出结构和数据目录：

```bash
python -m tools.experiments.v7.screen_road_cues \
  --proposal_npz output/20260829_XY条件增益可预测性_v06p1/seed1024_val3769_v01/proposals.npz \
  --kitti_root /mnt1/litianhong/kitti \
  --output_dir output/20260916_道路线索筛查_v07/seed1024 \
  --plane_source auto \
  --validate_only
```

`auto` 仅在本次所选帧的 plane 全部存在时统一读取 `training/planes`；否则所有帧统一回退为
`velodyne_depth` 中 `tag=2` 的真实 LiDAR 点拟合粗全局地面。不会使用
`tag=1` 的虚拟点。也可用 `--plane_source file` 强制要求现成 plane，或用
`--plane_source lidar_ransac` 强制所有帧采用相同的 RANSAC 来源。

先跑 100 帧 smoke：

```bash
python -m tools.experiments.v7.screen_road_cues \
  --proposal_npz output/20260829_XY条件增益可预测性_v06p1/seed1024_val3769_v01/proposals.npz \
  --kitti_root /mnt1/litianhong/kitti \
  --output_dir output/20260916_道路线索筛查_v07/seed1024_smoke100 \
  --plane_source lidar_ransac \
  --max_frames 100
```

确认 `missing_frame_count=0`、逐目标数量合理后，去掉 `--max_frames` 跑完整 val；随后把 proposal 路径换成 seed2048，独立复现。

## 决策顺序

输出同时包含 `road_inlier_ratio`、`road_fit_rmse_m`、proposal 邻域道路点数和最近道路点距离。应先排除“道路估计本身在远距失效”，再判断 road cue 是否无效。

1. 若主道路特征在两个 seed 上均接近随机（AUC 约 0.5，且 SMD 很小），停止 road-only gate，不进入大改动。
2. 若只有 `virtual_lidar_centroid_xy_gap_m` 有稳定信号，把方向改为多源可靠性，Road 只作辅助输入。
3. 若车底/道路特征在远距 harmed 子集有稳定信号，先做固定规则的离线 hard/soft mask 消融，再做第二阶段可学习 soft gate。
4. 只有第二阶段小 gate 改善 harmed 且基本不伤 beneficial，才考虑 voxel/backbone 级大改动。

V7-A 仍是整帧全局平面，只用于低成本筛查。若它有跨 seed 的稳定信号，下一步 V7-B 才使用 proposal 周围的真实道路点或 Patchwork++ patch 拟合 local road；不应把全局 plane 直接当作最终论文模块。

## 距离去混杂与 cross-seed 小实验

已有 `per_object.csv` 后，无需重跑点云即可做 5m 距离分层：

```bash
python -m tools.experiments.v7.analyze_distance_confounding \
  --input seed1024=output/20260916_道路线索筛查_v07/seed1024_val3769/per_object.csv \
  --input seed2048=output/20260916_道路线索筛查_v07/seed2048_val3769/per_object.csv \
  --output_dir output/20260917_几何支撑距离去混杂_v07/cross_seed
```

随后用独立 held-out 帧比较 distance-only 与 geometry-support Logistic：

```bash
python -m tools.experiments.v7.cross_seed_geometry_logistic \
  --dataset seed1024=output/20260916_道路线索筛查_v07/seed1024_val3769/per_object.csv \
  --dataset seed2048=output/20260916_道路线索筛查_v07/seed2048_val3769/per_object.csv \
  --output_dir output/20260917_几何支撑跨种子逻辑回归_v07
```

注意：当前逐目标筛查使用 GT matching 选取每个 GT 的最高分 matched proposal，只能验证机制与可预测性，不能直接报告部署 AP。进入网络 gate 前，必须先为全部推理 proposals 导出同样的因果前特征，并在完全不使用 GT 选择的条件下做离线路由/AP 验证。

## V7-P2：全 proposal Frozen Policy Value Test

先分别为两个 seed 导出无标签泄漏的全 proposal sidecar。该程序只从 proposal 导出读取 `frame_id`、`valid`、`initial_rois`：

```bash
python -m tools.experiments.v7.export_all_proposal_geometry \
  --proposal_npz output/20260829_XY条件增益可预测性_v06p1/seed1024_val3769_v01/proposals.npz \
  --kitti_root /mnt1/litianhong/kitti \
  --plane_source lidar_ransac \
  --output_dir output/20260918_全proposal几何特征_v07/seed1024

python -m tools.experiments.v7.export_all_proposal_geometry \
  --proposal_npz output/20260829_XY条件增益可预测性_v06p1/seed2048_val3769_v01/proposals.npz \
  --kitti_root /mnt1/litianhong/kitti \
  --plane_source lidar_ransac \
  --output_dir output/20260918_全proposal几何特征_v07/seed2048
```

正式全量前可以另设输出目录并添加 `--max_frames 100`。只有 `summary.json` 同时满足 `status=complete`、`scope=all_valid_inference_proposals_label_blind`、`failed_frame_count=0`，才能进入 AP routing。

随后运行双向冻结策略实验：

```bash
python -m tools.experiments.v7.run_frozen_geometry_policy \
  --seed_bundle 'seed1024=output/20260829_XY条件增益可预测性_v06p1/seed1024_val3769_v01=output/20260918_全proposal几何特征_v07/seed1024' \
  --seed_bundle 'seed2048=output/20260829_XY条件增益可预测性_v06p1/seed2048_val3769_v01=output/20260918_全proposal几何特征_v07/seed2048' \
  --split_file output/20260829_XY条件增益可预测性_v06p1/split_v01.json \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --gain_threshold 0.01 \
  --routing_rates 0.01 0.03 0.05 0.10 0.15 \
  --output_dir output/20260918_冻结几何策略AP验证_v07
```

训练标签只在 `explore_train` 中用于拟合，且每个 GT 只留最高 Fusion 分数 proposal；概率阈值只在同 seed 的 calibration 帧按候选 routing rate 选择。冻结后，策略应用到另一 seed held-out 帧的所有有效 proposals，保持 Fusion score 和非 XY 参数不变。

消融固定为：

- `M1`: virtual/LiDAR 数量；
- `M2`: M1 + virtual-LiDAR centroid gap；
- `M3`: M2 + road support count/distance；
- `M4`: M3 + road-height 弱特征。

只有两个方向 held-out 的 `delta_3d_moderate` 均为正，并且 harmed recovery 明显高于 beneficial damage，才进入真正的 RoI soft gate。
