# Voxel R-CNN 的 KITTI-mini G3 对照实验

从已跑通 G2 的 VirConv 根目录执行。增量包只增加 6 个 G3 文件，沿用服务器的 checkpoint.py 兼容修复、G0 预训练权重、mini_train.py、run_mini.py、evaluate.py、diagnostics.py 和原有编译算子。无需 G1/G2 训练产物。不要用旧版未修复的 Windows 文件覆盖服务器环境。

```bash
conda activate spconv2
cd ~/VirConv
python -m zipfile -e voxel_g3_mini.zip .
export CUDA_VISIBLE_DEVICES=0
export DATA=/mnt1/litianhong/kitti
export MINI=/mnt1/litianhong/kitti_mini_1200_seed1024
OUT=/mnt1/litianhong/virconv_outputs/voxel_g3_$(date +%Y%m%d_%H%M%S)
bash tools/experiments/voxel_rcnn/run_g3.sh "$OUT"
```

脚本先跑 CPU 单元测试和独立 smoke（每组 2 次更新，16 帧验证，无 AP），再启动 full。复用同一 OUT 重跑可从完整 epoch 和已落盘预测恢复。仅使用自己生成并信任的缓存。代码或数据有变化时使用新 OUT。

## 对照设计

- G0 权重严格加载。所有层包括 BN 保持 eval、冻结，逐轮核对状态。训练和验证共用 TEST 提案路径，取原始 100 个候选的 256 维 RoI 特征，处理原始分数至少 0.3 且车长大于 1 m 的有效精修框。输入点由精修框实际裁剪，最多 64 点。无观测时原框不动。GT 仅用于训练监督及推理后的评估。
- 两组共用同一次前向的所有输入与目标、初始权重、点编码器结构、优化设置与预算，每组独立 AdamW，学习率 0.001、权重衰减 0.01、梯度范数上限 10。每组 137434 个可训练参数。seed 666，固定 mini 1200，batch 4，4 轮各 300 步。
- G3-1 预测普通 648 维向量。G3-2 将同维输出用于 216 点模板的平滑形变，通过生成点相对模板的位移和观测匹配残差预测边界。模板只用 mini 训练库，按车框归一化，双轴镜像聚合，为类别近似先验。仅 G3-2 增加 0.2 倍的观测到表面距离和远端辅助监督。两组对比检验这套几何生成与监督的合并作用。
- 两组均用 17 个离散偏移档位（-0.8 至 +0.8 m，间隔 0.1 m）和质量门控。正样本为精修框 IoU ≥ 0.55 且有观测，IoU < 0.25 的背景用于抑制门控。质量标签来自未门控修正对远端绝对误差的改善。预测距离为偏移期望乘门控，沿车长远向更新长度和一半中心位移。近端不动，宽、高、航向和分类分数不变，沿用原版 NMS。几何近端由雷达相对位置确定，不能等同于直接可见性。
- 训练完成后，3769 个验证帧每帧只跑一次冻结检测器。G0 和 8 个 G3 快照分别执行后处理与 KITTI 评估。主比较为第 4 轮 Car 3D IoU 0.7 的 R40，其他轮用于观察趋势。

## 输出

- full/comparison.csv 共 9 行。先比较 G3-1 与 G0，再比较同轮 G3-2 与 G3-1。rescued/lost 和 far_sparse_hits 使用沿用的逐车诊断匹配，与官方 AP 分开看。far 指前向 50–70.4 m，sparse 指 6–15 点。
- full/boundaries.csv 按 G0 最终框对每辆有效难度车辆的最大 IoU 固定候选索引，纳入 IoU ≥ 0.5 的车辆。远端有符号误差取 GT 与预测中心差在 G0 车长远向上的投影加半个车长差。critical 为 [0.5,0.7)，good 为 ≥ 0.7。均值是绝对误差，单位厘米。用同一候选追踪几何变化，避免 NMS 换框干扰。
- full/pair_01.pth 至 pair_04.pth 保存两组各自 head 权重、模板及优化器，配合原版 G0 使用。各组 epoch 目录保存预测缓存、官方指标与逐车诊断。G3 的 train.json 含实际更新数、输入和冻结权重摘要。两组 loss 含不同监督项，不能直接比较总值。
- 兼容 Python 3.9 和 torch 1.8.1。新代码按 torch.load 签名选择参数，显式检查梯度，一个优化器只有一组可训练参数。服务器 CUDA、spconv 与 KITTI 官方指标以实际运行为准。

