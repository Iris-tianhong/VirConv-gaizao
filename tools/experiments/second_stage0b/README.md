# SECOND 阶段 0B

只同步 tools/experiments/second_stage0b 到原 VirConv 工程，保留已跑通的同级 second_stage0 和 pretrained/second_7862.pth。依赖与 E2 相同。使用三类冻结 SECOND、完整 val 和原始反射强度，报告 Car。仅 I0 将补回点强度置零。GT 和被抽掉的回波均为诊断用的额外信息，不能用作部署性能。

## 运行

在服务器 VirConv 根目录，使用现有环境。每次指定新输出目录。

```bash
export CUDA_VISIBLE_DEVICES=0
DATA=/mnt1/litianhong/kitti
OUT=/mnt1/litianhong/virconv_outputs/second_stage0b

python -B -m unittest tools.experiments.second_stage0b.test_geometry -v
python -B -m tools.experiments.second_stage0b.run --data-root "$DATA" --out "$OUT/smoke" --max-frames 16
python -B -m tools.experiments.second_stage0b.run --data-root "$DATA" --out "$OUT/full"
```

可选分批，以下三条替代 full 命令。F0、F1 的结果用于后两批的共同对照，不需要重复运行。

```bash
python -B -m tools.experiments.second_stage0b.run --data-root "$DATA" --out "$OUT/range" --groups F0 F1 F2 F3 F4
python -B -m tools.experiments.second_stage0b.run --data-root "$DATA" --out "$OUT/noise" --groups G1P G1C G2P G2C G3P G3C G4P G4C G5P G5C
python -B -m tools.experiments.second_stage0b.run --data-root "$DATA" --out "$OUT/budget" --groups H1 H2 H3 H4 I0
```

默认随机种子 1024。可用 --seed 调整。按帧生成随机数，同种子单独运行与全组运行一致。相同帧的相同输入复用前向结果，跨帧不复用。每 100 帧打印进度。子集只检查流程，不计算 AP。每次运行先保存各组预测，再逐组评测。

## 对照

- F0 = E1，原模拟 16 线。F1 = E2，只补中心水平距离 ≥40 m 的 Car。F2 补 [20,40) m。F3 补 ≥20 m。F4 补全部 Car。沿用 E2 的非地面筛选和原始点顺序。范围扩大也会增加点数，F 组不能直接说明同预算效率。
- G0 和 H5 共用 F1，传入别名也只输出 F1。G1 到 G5 的标准差分别为 0.1、0.2、0.5、1、2 米，后缀 P 为逐点独立高斯，C 为同车共享高斯偏差。每种模式共用标准正态样本，按档位缩放。只改变 F1 补回点的校正相机 Z，沿含 P2 平移的相机射线移动，维持投影。C 共享深度差，不保证刚体形状。重叠框内点只添加一次，C 归入第一个符合条件的远车框。保留原点强度，越出检测范围直接丢弃并统计。
- H1 至 H4 对 F1 补回点按 10%、25%、50%、75% 概率保留。共用均匀随机数，低比例集合是高比例的子集。允许单车补零点，实际比例看 added。H5 为 100%。
- I0 与 F1 的 XYZ 完全一致，只把补回点的反射强度设为 0。用于判断真实反射强度对 Oracle 的贡献。
- 所有组只在补回点上做干预，原始 16 线不变。G、H、I 都以 F1 为参照，不与新的距离范围混用。

## 结果核对

1. summary.json 的 status 应为 complete，正式实验 frames 为 3769，checkpoint.tensors 为 163。检查 partial_scans，保留原 8 帧不完整扫描。points.csv 中 E2_added 为参考补点数，各组 added 是体素化前实际新增数，clipped 是越界数。G 组两者相加应等于 E2_added。summary 中 Z 误差统计在裁剪前计算。
2. 对照旧 oracle/points.csv 的 E1 和 E2_added。已下载实验总数分别为 17,550,863 与 45,616。不同 NumPy 版本可能影响边界判定，本地 1.24.4 在 004124 帧曾多选一个车框边界点，2.3.5 与旧结果一致。以同环境 F0、F1 为准。旧 Car Moderate 3D AP_R40 分别为 56.7283、62.4879。
3. comparison.csv 汇总各组 AP（百分制）、Moderate 条件下召回（0 到 1）和补点数。完整报告为各组 txt，预测为 pkl。summary.json 保留原始分桶、命中数及匹配目标的中心误差。召回沿用阶段 0 的预测分数 ≥0.1、3D IoU ≥0.7 贪心一对一匹配，按补点前点数分组，不等同于 KITTI AP。
4. 看 F3 对 F1 的整体 AP 和 20–40 m 召回增量，再看 F4 对 F3。比较同一档 P 和 C 相对 F1 的损失。H 组用实际补点数和远车召回评估预算。比较 I0 和 F1。单种子的小幅波动不宜直接判为稳定提升。
