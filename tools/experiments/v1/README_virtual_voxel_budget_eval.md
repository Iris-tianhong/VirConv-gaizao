# 固定虚拟体素预算下的证据选择验证

该目录的代码是独立、推理期的实验适配器：不会改写 VirConv 源码、YAML、checkpoint 或 `data/` 中任何文件。它只在当前 Python 进程中临时替换虚拟点丢弃函数；进程结束或抛出异常时，原方法会恢复。

## 前置条件

必须在可运行原 VirConv-T checkpoint 的完整环境中执行：PyTorch、Numba、spconv 及项目编译扩展都要可用。先从仓库根目录激活该环境；随后所有新输出都位于 `output/20260824_虚拟体素证据选择验证_v01/`。

当前实现限定 `--workers 0`，因为每帧真实 LiDAR 点和统计记录由当前进程的运行时适配器保存。第一轮采用 `--budget_mode stvd`：每帧从原 StVD 输出测得 `K_f` 个虚拟占据体素，Random 和 Complementary 均选择同一个 `K_f`。

## 首轮三组完整验证命令

```powershell
python -m tools.experiments.run_virtual_voxel_budget_eval --strategy stvd --budget_mode stvd --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth --batch_size 1 --workers 0 --save_to_file
python -m tools.experiments.run_virtual_voxel_budget_eval --strategy random --budget_mode stvd --seed 1024 --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth --batch_size 1 --workers 0 --save_to_file
python -m tools.experiments.run_virtual_voxel_budget_eval --strategy complementary --budget_mode stvd --seed 1024 --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth --batch_size 1 --workers 0 --save_to_file
```

每次运行产生：

- `eval/`：原 KITTI evaluator 的 BEV/3D AP 输出与 `result.pkl`；
- `voxel_statistics.jsonl`：逐帧候选数、目标/实际保留体素数、短缺、重叠及距离分布；
- `voxel_statistics_summary.json`：全局重叠率、短缺帧数和距离 bin 汇总；
- `arguments.json`、`evaluation.log`：可复现参数与日志。

检查每组三个 `voxel_statistics_summary.json`：Random 与 Complementary 的 `budget_shortfall_frames` 应为零；Complementary 的 `overlap_rate` 应不高于 Random。若后者不成立，先检查数据中空 LiDAR 体素是否已不足以满足 `K_f`，不要直接解释 AP。

## 先运行三帧无 GPU 烟雾检查

```powershell
python -m tools.experiments.run_virtual_voxel_budget_eval --strategy complementary --budget_mode stvd --max_samples 3 --stats_only --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth --batch_size 1 --workers 0
```

## 后续预算曲线

确认首轮结果后，对每个 `r in {0.05, 0.10, 0.20, 0.30, 0.50}` 和每个策略运行：

```powershell
python -m tools.experiments.run_virtual_voxel_budget_eval --strategy complementary --budget_mode ratio --budget_ratio 0.20 --seed 1024 --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth --batch_size 1 --workers 0 --save_to_file
```

`ratio` 模式令每帧 `K_f = floor(r * N_f)`，其中 `N_f` 是候选虚拟占据体素数。StVD 的 ratio 模式先使用原 StVD 选中的体素；若数量不足，再以确定性方式补齐，保证三种策略的体素预算一致。

## 结果解释边界

该 checkpoint 在原 StVD 输入分布上训练。Complementary 超过 StVD 是强的正向筛查证据；轻微下降只能说明存在未微调的输入分布偏移，不能否定后续可训练的证据选择方向。
