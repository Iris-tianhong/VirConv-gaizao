# R0：道路局部连续性补全可行性实验

该实验不训练、不修改 VirConv，只回答一个问题：把中距离道路块人为稀疏到 10%/20%/30% 后，邻近道路连续性是否能比直接稀疏拟合更准确地恢复道路平面。

## 固定协议

- 范围：LiDAR `x=5~70 m, y=-8~8 m`；目标伪真值块为 `x=25~40 m`。
- patch：`5 m x 2 m`。
- 伪真值：完整道路点不少于 20 个、平面 RMSE 不超过 0.12 m 的 patch。
- A `sparse_fit`：只拟合降采样后的目标 patch。
- B `neighbor`：使用同一横向车道、紧邻且更靠近车辆的可靠 patch。
- C `similarity_guided`：稀疏点数据项 + 邻居平面连续性先验。相似度仅使用稀疏目标点和邻居，不读取目标完整平面，避免伪真值泄漏。
- 无效拟合直接计入失败；默认 `Height MAE > 0.2 m` 也计为失败。
- 默认每个 patch、每个保留率重复随机采样 20 次，随机种子固定。

道路点优先读取 `training/ground_patchworkpp/<frame>.npz` 的 `ground_mask`。没有对应掩码时，脚本按每个 patch 的低高度分位数做纯几何回退；汇总文件会记录实际来源。

## 运行

100 帧正式实验：

```bash
python -m tools.experiments.v9.road_completion_r0 \
  --kitti_root E:/litianhong/kitti \
  --max_frames 100 \
  --output_dir output/road_completion_r0/frame100
```

若原始点云不在标准位置：

```bash
python -m tools.experiments.v9.road_completion_r0 \
  --velodyne_dir /mnt1/litianhong/kitti/training/velodyne \
  --ground_dir /mnt1/litianhong/kitti/training/ground_patchworkpp \
  --max_frames 100 \
  --output_dir output/v9/road_completion_r0/frame100
```

先做 5 帧 smoke 时可加 `--max_frames 5 --repeats 3`。如需限定官方 train/val 帧，传入 `--split_file <path/to/ImageSets/val.txt>`。

## 输出与判定

- `per_trial.csv`：每帧、patch、保留率、重复和方法的明细；
- `summary.json`：聚合指标、数据来源、阈值和机器可读判定；
- `report.md`：最终对比表。

默认 `GO` 同时要求：C 在 10%/20%/30% 三档相对 A 的 Height MAE 均至少下降 20%，C 的各档 MAE 均不超过 0.15 m、均不差于简单邻居基线 B，且超过 60% 的有效帧中 C 胜过 A。否则输出 `NO_GO`，不建议继续接 VirConv。

测试：

```bash
python -m pytest tools/experiments/v9/test_road_completion_r0.py -q
```

## Structured R0 与 R0.5

正式 structured R0 从同一帧真实 `40–50 / 50–60 / 60–70 m` ground patch 提取点数及归一化 BEV 分布，再映射到 `25–40 m` 伪真值 patch：

```bash
python -m tools.experiments.v9.road_completion_r0_structured \
  --velodyne_dir /mnt1/litianhong/kitti/training/velodyne \
  --ground_dir /mnt1/litianhong/kitti/training/ground_patchworkpp \
  --max_frames 100 \
  --output_dir output/v9/road_completion_r0_structured/frame100
```

R0.5 只增加一个固定保护：`N_sparse<=3` 时不允许目标三点平面否定道路先验，改由前两个可靠 patch 的连续性决定是否传播最近邻平面。数据、patch、thinning、seed、正则强度和其他阈值不变：

```bash
python -m tools.experiments.v9.road_completion_r0_structured \
  --velodyne_dir /mnt1/litianhong/kitti/training/velodyne \
  --ground_dir /mnt1/litianhong/kitti/training/ground_patchworkpp \
  --max_frames 100 \
  --extreme_sparse_safeguard \
  --output_dir output/v9/road_completion_r05_structured/frame100
```

Structured 汇总同时报告 mean、P90、`MAE>0.2m` 失败率和 `MAE>1m` 灾难计数。GO 门固定为：各距离段 mean MAE 至少改善 20%、Guided MAE 不超过 0.15m、P90 不恶化、失败率不恶化且 frame win rate 至少 60%。Neighbor 仍是重要基线，但不作为必须逐段击败的 GO 条件；该项会作为诊断字段保留并在 `decision_rule` 中明确记录。

已有 structured 明细可在不重跑点云、不覆盖历史结果的情况下重算修正后的 summary：

```bash
python -m tools.experiments.v9.road_completion_r0_structured \
  --summary_only_csv output/v9/road_completion_r0_structured/frame100/per_trial.csv
```

点数诊断：

```bash
python -m tools.experiments.v9.analyze_road_completion_r0_counts \
  --input_csv output/v9/road_completion_r0/frame100/per_trial.csv
```

Structured/R0.5 测试：

```bash
python -m pytest tools/experiments/v9/test_road_completion_r0_structured.py -q
```

## R1：真实远距离 holdout

R1 不再 synthetic thinning。对真实 `40–50 / 50–60 / 60–70 m` patch 做 leave-one-out：每次隐藏一个真实道路点，用其余点运行冻结的 Sparse Fit、Neighbor 和 R0.5，最后只在隐藏点处评价。

传播链从近处两个满足 R0.5 原始可靠门槛（默认至少 20 点、RMSE 与坡度门不变）的连续 seed patch 启动，随后逐 patch 向远处运行冻结 R0.5。不会为了远距覆盖率把“可靠 source”门槛临时降到 4 点。目标至少需要 4 点，保证隐藏 1 点后 Sparse Fit 仍有 3 点可用。

```bash
python -m tools.experiments.v9.road_completion_r1_holdout \
  --velodyne_dir /mnt1/litianhong/kitti/training/velodyne \
  --ground_dir /mnt1/litianhong/kitti/training/ground_patchworkpp \
  --max_frames 100 \
  --output_dir output/v9/road_completion_r1_holdout/frame100
```

输出包括 `per_holdout.csv`、`per_patch.csv`、`summary.json` 和 `report.md`。除 MAE、P90、失败率与灾难率外，必须同时检查：真实远距 patch 中有多少满足 `N>=4`，以及其中有多少能获得合法的上游传播链。自动判定只代表可评价 patch；覆盖率单独报告，不能被 GO 掩盖。

```bash
python -m pytest tools/experiments/v9/test_road_completion_r1_holdout.py -q
```

## R1-E：真实极稀疏 patch 诊断

R1-E 只研究真实 `N=1/2/3` 的 40–70 m patch。Leave-one-out 后局部点不足以拟合平面，因此不报告 Sparse Fit，也不把它的 invalid 计作失败。固定比较：

- `recursive_r05`：冻结的 R0.5 顺序传播链；
- `nearest_n4_local`：同一横向分块中最近的、至少 4 点且通过原 RMSE/坡度门的前序局部面；
- `nearest_n20_seed`：最近的原始 R0.5 可靠 seed 面。

```bash
python -m tools.experiments.v9.road_completion_r1_extreme_sparse \
  --velodyne_dir /mnt1/litianhong/kitti/training/velodyne \
  --ground_dir /mnt1/litianhong/kitti/training/ground_patchworkpp \
  --max_frames 100 \
  --output_dir output/v9/road_completion_r1_extreme/frame100
```

结果按距离段及 `N=1/2/3` 分层报告 MAE、P90、失败率、灾难率、source 距离与每种方法的覆盖率。该程序是最后一次适用范围诊断，固定输出 `route_decision=MANUAL_REVIEW`，不会根据这 100 帧继续自动调 gate 或修改 R0.5。

```bash
python -m pytest tools/experiments/v9/test_road_completion_r1_extreme_sparse.py -q
```
