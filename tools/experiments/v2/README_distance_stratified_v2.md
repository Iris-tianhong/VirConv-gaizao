# 实验 1-V2：距离分层互补虚拟证据选择

V2 不修改 VirConv 源码、配置、checkpoint 或数据。它在独立 Python 进程中临时拦截虚拟点丢弃：对每个验证场景、每个 `ROT_NUM=3` 变换分支和四个距离段，读取原 StVD 的占据虚拟体素预算 `K_(f,t,b)`，然后让 Random-Stratified 与 C-Stratified 严格匹配该预算。

## 先跑三场景统计检查

在 AutoDL 的完整 `spconv2` 环境、仓库根目录执行：

```bash
python -m tools.experiments.run_distance_stratified_eval \
  --strategy complementary_stratified --seed 1024 --stats_only --max_samples 3 \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --batch_size 1 --workers 0
```

对刚生成目录中的 `voxel_statistics.jsonl` 运行：

```bash
python -m tools.experiments.validate_distance_stratified_v2 --statistics 输出目录/voxel_statistics.jsonl
```

必须显示 `V2 budget invariants passed` 后，才运行完整验证。

## 九组完整实验

```bash
for seed in 1024 2025 3407; do
  for strategy in stvd random_stratified complementary_stratified; do
    python -m tools.experiments.run_distance_stratified_eval \
      --strategy "$strategy" --seed "$seed" --batch_size 1 --workers 0 --save_to_file \
      --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
      --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth || exit $? 
  done
done
```

每次运行的 `voxel_statistics_summary.json` 中，检查：

- `evaluation_scenes` 必须为 `3769`；
- `selection_calls` 必须为 `11307`；
- `selection_calls_with_shortfall` 必须为 `0`；
- Random-Stratified 与 C-Stratified 的每个 `stratum_totals.selected_voxels` 必须与对应同种子 StVD 运行的数值完全相同。

主表报告 Car `3D AP_R40 @ 0.70` 的 Easy/Moderate/Hard 与 BEV 对应数值；对每种策略统计三个 seed 的均值和标准差。主比较为 3D Moderate 和 Hard。
