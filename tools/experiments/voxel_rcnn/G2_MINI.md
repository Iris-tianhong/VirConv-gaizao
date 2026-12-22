# KITTI-mini 车辆表面补全对照

在已经运行过 G1 的服务器 VirConv 根目录解压增量包，沿用原环境、原版权重和 KITTI 数据。代码只增加 G2 文件。需要原版 G1 的 run_mini.py、mini_train.py、surface.py、voxelrcnn_head.py 及其依赖。匹配算法使用原环境的 SciPy。

```bash
unzip -o voxel_g2_mini.zip
export CUDA_VISIBLE_DEVICES=0
export DATA=/mnt1/litianhong/kitti
export MINI=/mnt1/litianhong/kitti_mini_1200_seed1024
OUT=/mnt1/litianhong/virconv_outputs/voxel_g2_$(date +%Y%m%d_%H%M%S)
echo "$OUT"
bash tools/experiments/voxel_rcnn/run_g2.sh "$OUT"
```

脚本先跑单元测试和两组短检查。短检查在独立目录中，补全器 3 步，检测训练 2 步，验证 16 帧，不报 AP。正式实验从头独立初始化，共 8 次完整检测验证。每轮对每帧只前向一次，同时保存诊断。训练每 25 步、验证每 100 帧输出进度。查看 tail -f "$OUT/full.log"。

## 实验协议

1. 两组共用 full/pairs.npz。在 mini 的单模态 Car 采样库内选取前向 0 < x ≤ 30 m、有效难度、框内实测点至少 256 的车辆。框内判定留 2 mm 容差。每辆构造 4 对样本，连续裁去部分水平视角并按 0.4° 仰角分带抽稀，随机保留 10–30 点。该退化近似模拟稀疏和遮挡。目标为保留点和同一车辆被移除的实测点，共 216 个。无法监督原始扫描没有看到的表面。样本根据有合格车辆的帧号固定划出约 10% 给补全器留出评估，检测微调仍使用 1200 帧。KITTI val 的 3769 帧只用于检测验证。
2. 在训练配对中对目标框中心、尺寸、方向施加相同扰动，用扰动后的局部坐标及尺寸归一化。匈牙利匹配仅给 216 个网格位置分配训练目标，采用同一份固定对应关系。训练和检测时补全器输入为局部稀疏点和有效数量，GT 不进入检测推理。实际候选框按各轴扩大到 1.2 倍裁点，按点序等间隔取至多 30 点。无点 RoI 残差置零。1–9 个点的推理属于超出合成训练稀疏度的测试。
3. 同一网络 30499 参数，同一初始权重、样本序列、AdamW 0.001、权重衰减 0.01、梯度裁剪 10、batch 32、1200 步。G2-1 从零偏移直接回归目标偏移。G2-2 在偏移空间从标准差 0.15 的高斯噪声出发，采 t∈[0,1)，用线性插值状态预测目标偏移减起始噪声的速度。两组各自使用 MSE。推理时 G2-2 每个 RoI 单次随机采样、4 步 Euler，G2-1 一次直接预测。流模型的采样计算量更高。每轮验证用相同的独立采样种子，无多次择优。
4. 两个补全器分别冻结。检测器从同一个 voxel_rcnn_car_84.54.pth 严格加载，不接着 G1-B 训练。保留原 RoI Head 微调和 G1 的 2 层 Transformer、点前景评分、PointNet 式池化及零初始化残差融合。只改变注入的生成坐标及其对应的点前景标签。冻结骨干、一阶段及对应 BN。检测损失加 0.2 倍点分类 BCE。AdamW，原头 1e-4、融合分支 1e-3。seed 666，batch 4，4 轮，每轮 300 次更新。验证 batch 1。严格核对两组补全器初始参数与训练顺序、检测可训练参数初值、实际增广点云、帧序和更新数。逐轮记录候选框与裁点的哈希。如果 G2-2 的 condition_match 为 False，表明候选或输入条件并非逐字节一致，应检查数值非确定性后再归因。
5. 主比较为第 4 轮同轮 Car 3D AP R40 Moderate，IoU 0.70。同步查看 50–70.4 m、6–15 点及二者交集的精修后覆盖数和最终命中数。逐车及分组口径沿用 G_MINI.md。G1-B 与 G2 的监督、生成器和训练方式均不同，不宜将两者差异仅归因于 Flow Matching。

## 输出与恢复

- full/pairs.json 记录数据校验值及分组规模。full/G2-1 和 full/G2-2 各有 generator.pth 和 generator.json。后者的 hidden_to_generated_m 表示目标内被删点到最近生成点的平均距离，generated_to_target_m 表示生成点到目标点集的反向距离，chamfer_m 为全部目标与生成点双向距离均值，单位为米。hidden_to_observed_m 为直接复用输入的参考。不可比较两种目标函数的原始 loss 大小。
- full/comparison.csv 含 8 行。各 epoch 目录保存 roi.pth（含冻结补全器、检测头和优化器）、train.json、predictions.pkl、metrics.txt、summary.json、groups.csv、cars.csv 和 timing.json。G2-2 额外保存相对同轮 G2-1 的 vs_G2-1.csv。G1 的指标可直接查看旧目录。
- 相同代码、数据和设置下，指定原 OUT 路径再次执行 bash 命令，自动复用采样缓存、补全权重、轮末检查点及完整预测。中断的步骤从上一个完整保存点继续。不同设置使用新的 OUT。只加载本人生成且可信的缓存。
- 8 份预测和训练记录都齐全后，仅重算指标可执行以下命令，仍需 CUDA 计算 IoU。

```bash
python -B -u -m tools.experiments.voxel_rcnn.run_g2 \
  --data-root "$DATA" --mini "$MINI" --out "$OUT/full" --eval-only
```

