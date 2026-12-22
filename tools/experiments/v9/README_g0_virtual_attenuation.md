# G0：Virtual Feature Attenuation Oracle

本实验只验证一个问题：冻结 VirConv-T 后，在 Fusion 入口将虚拟特征乘以
`alpha = 0, 0.25, 0.5, 0.75, 1`，是否能稳定改善 Fusion harmed proposals，且
最优 alpha 是否与真实几何支撑有关。

不会训练网络，也不会修改模型权重。运行器通过 forward pre-hook 同时干预
`roi_head.cls_layers[0]` 和 `roi_head.reg_layers[0]` 的输入前半段；该前半段对应
`ted_head.py` 中 `final_feat = [cur_feat_mm, cur_feat]` 的 `cur_feat_mm`。

## 固定输入

- 模型：`tools/cfgs/models/kitti/VirConv-T.yaml`
- 权重：`output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth`
- detector seeds：1024、2048
- reference：V6-P1 `proposals.npz`
- geometry：对本次 G0 `initial_rois` 重新运行 V7 exporter
- batch size：1
- workers：0
- 全量决策：3769 个 KITTI val frames

历史 reference 只固定数据 split 和 frame 顺序。proposals、GT matching、F/PXY
harm 标签均在本次运行内生成，避免跨进程 dense NMS 分叉造成错位。

每帧 backbone 和 dense head 只运行一次，五个 alpha 共用完全相同的上游 GPU
features/proposals。alpha=1 直接采用无 hook control；其余四档只重跑 ROI head。
运行器还会重复一次无 hook ROI，最大 box 误差超过 `2e-4` 时判定当前环境不具备
可靠的 intervention 可比性。所有 ROI 分支共用同一份 Python、NumPy、Torch
CPU/CUDA RNG 快照，结束后恢复到一次 control 后的状态。

## 运行

先分别导出两个 seed：

```powershell
python -m tools.experiments.v9.run_g0_virtual_attenuation \
  --seed 1024 \
  --reference_npz output/20260829_XY条件增益可预测性_v06p1/seed1024_val3769_v01/proposals.npz \
  --output_dir output/v9/20260929_G0虚拟特征降权/seed1024

python -m tools.experiments.v9.run_g0_virtual_attenuation \
  --seed 2048 \
  --reference_npz output/20260829_XY条件增益可预测性_v06p1/seed2048_val3769_v01/proposals.npz \
  --output_dir output/20260929_G0虚拟特征降权/seed2048
```

对两个 G0 导出重新提取严格对齐的 geometry（按实际 KITTI 根目录修改）：

```powershell
python -m tools.experiments.v7.export_all_proposal_geometry \
  --proposal_npz output/v9/20260929_G0虚拟特征降权/seed1024/g0_attenuation.npz \
  --kitti_root /mnt1/litianhong/kitti \
  --output_dir output/v9/20260929_G0虚拟特征降权/geometry1024

python -m tools.experiments.v7.export_all_proposal_geometry \
  --proposal_npz output/v9/20260929_G0虚拟特征降权/seed2048/g0_attenuation.npz \
  --kitti_root /mnt1/litianhong/kitti \
  --output_dir output/v9/20260929_G0虚拟特征降权/geometry2048
```

再生成四张表和跨 seed 判定；分析器会核对 geometry 中记录的 G0 SHA256：

```powershell
python -m tools.experiments.v9.g0_virtual_attenuation \
  --input 1024=output/v9/20260929_G0虚拟特征降权/seed1024/g0_attenuation.npz \
  --input 2048=output/v9/20260929_G0虚拟特征降权/seed2048/g0_attenuation.npz \
  --geometry 1024=output/v9/20260929_G0虚拟特征降权/geometry1024/all_proposal_geometry.npz \
  --geometry 2048=output/v9/20260929_G0虚拟特征降权/geometry2048/all_proposal_geometry.npz \
  --output_dir output/v9/20260929_G0虚拟特征降权/analysis
```

可先加 `--max_samples 2` 做 CUDA smoke test。smoke 输出只检查执行和对齐；分析器
会标记为 `SMOKE_ONLY/INCOMPLETE`，不会产生科学 GO/NO_GO。

## 输出

每个 seed 的分析目录固定输出：

1. `response_by_group.csv`：harmed、beneficial、neutral、45m+ 和全体在五个 alpha 下的 mean IoU / XY error。
2. `support_bins.csv`：LiDAR support 四分位区间、mean optimal alpha 和 attenuation rate。
3. `support_associations.csv`：support feature 与 optimal alpha 的 Spearman，以及 should-attenuate AUC。
4. `headroom_metrics.csv`：benefit/damage rate、oracle IoU/XY gain、IoU 0.5/0.7 crossing。

同时输出 `summary.json` 和 `report.md`。最优 alpha 的并列最大值保守地选择更大的
alpha，避免把无收益的样本误计为 attenuation headroom。

## 预注册 GO 门

两个 seed 都必须同时满足：

- harmed benefit rate >= 20%；
- mean oracle IoU gain >= 0.005；
- harmed 与 beneficial 的 mean best-nonunit gain 差 >= 0.005；
- beneficial nonunit damage rate <= 20%；
- 至少一个真实几何支撑特征的 direction-free AUC >= 0.57。

此外，至少一个真实几何支撑特征必须在两个 seed 上相关方向一致且 AUC 均通过。
任一全量 seed 不通过即为 `NO_GO`；缺少全量结果则为 `INCOMPLETE`。
