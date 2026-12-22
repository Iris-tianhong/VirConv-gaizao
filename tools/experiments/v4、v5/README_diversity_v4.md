# V4：0.1 m 局部去相关的配对验证

V4 不引入新采样器，也不修改 VirConv 或 V3。它只重跑并汇总 9 个完全一致口径的 V3 实验：三个 seed（`1024`、`2025`、`3407`）各跑 `stvd`、`random_native_bin`、`diversity`（`h=0.1`）。所有三种方法必须使用同一个 VirConv-T checkpoint、KITTI val、batch size、workers 和原生 10-bin StVD 预算。

## 每条命令的公共部分

在 AutoDL 的 `/root/VirConv`、`spconv2` 环境中，将下面公共部分原样附在每条命令后：

```bash
--coarse_size 0.1 --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth --batch_size 1 --workers 0
```

## 九次完整推理

逐条执行；不要用 V3 旧日志替代这九次重跑结果。

```bash
python -m tools.experiments.run_diversity_v3_eval --strategy stvd --seed 1024 --coarse_size 0.1 --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth --batch_size 1 --workers 0
python -m tools.experiments.run_diversity_v3_eval --strategy random_native_bin --seed 1024 --coarse_size 0.1 --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth --batch_size 1 --workers 0
python -m tools.experiments.run_diversity_v3_eval --strategy diversity --seed 1024 --coarse_size 0.1 --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth --batch_size 1 --workers 0
```

对 `2025` 和 `3407` 重复上面三条，只替换 `--seed` 数值。每次完成后记下输出目录；目录名类似：

```text
output/20260827_StVD分箱去相关证据验证_v03/diversity_h0.1_seed1024_YYYYMMDD-HHMMSS
```

## 汇总命令

把下方的九个目录替换成各次实际输出目录；可以整条一次粘贴执行。

```bash
python -m tools.experiments.summarize_diversity_v4 --stvd 1024=STVD_1024_DIR 2025=STVD_2025_DIR 3407=STVD_3407_DIR --random 1024=RANDOM_1024_DIR 2025=RANDOM_2025_DIR 3407=RANDOM_3407_DIR --diversity 1024=DIVERSITY_1024_DIR 2025=DIVERSITY_2025_DIR 3407=DIVERSITY_3407_DIR --output_dir output/20260828_StVD分箱去相关证据验证_v04
```

## 结果文件与判定

- `v4_summary.json`：机器可读的输入路径、各 seed 原始值、配对差值和判定。
- `v4_seed_pairs.csv`：每个 seed 一行，所有值都是 `Diversity-0.1 − Random-native-bin`。
- `v4_report.md`：便于直接放入实验记录的表格与结论。

汇总前会检查每个 native bin 的 `selected_voxels == target_voxels` 且 `shortfall == 0`；失败时不会生成报告。结构指标按完整 `(frame_id, branch_id)` 的 selected set 记录，不会对 10 个 native bin 做等权平均。

继续相关性预算路线的工程门槛是：三个结构差值方向均符合预期、至少两个 seed 的 `Δ3D R40 Moderate` 为正、平均 `ΔAP >= +0.15`，并且平均 `3D Hard`、`BEV Moderate` 没有下降。该门槛是 go/no-go 工程判断，不是统计显著性结论。
