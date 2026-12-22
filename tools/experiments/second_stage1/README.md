# 阶段 1　模拟 16 线 PENet 与单分支 SECOND

只同步本目录，沿用 VirConv 工程内 tools/PENet、tools/experiments/second_stage0、second_stage0b 和 pretrained/second_7862.pth。在 VirConv 根目录用之前的 CUDA 环境运行。不训练，不读取或写入 velodyne_depth。现有 64 线 VirConv 混合点云不能作为 16 线输入，也没有用于计算下列指标。

## 运行

数据根目录沿用 KITTI Object 的 ImageSets/val.txt、kitti_infos_val.pkl、training 下的 image_2、velodyne、calib、ground_patchworkpp。PENET 请指向本人信任的原版完整 C2 训练 checkpoint（含 model 字段）。示例中 tools/PENet/pe.pth.tar 是本地已核对的官方权重，若使用自己训练的模型，请明确替换路径并为每份权重使用单独的缓存和结果目录。

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/mnt1/litianhong/kitti
PENET=tools/PENet/pe.pth.tar
OUT=/mnt1/litianhong/virconv_outputs/second_stage1
CACHE="$OUT/penet16"

python -B -m unittest tools.experiments.second_stage1.test_geometry -v
python -B -m tools.experiments.second_stage1.cache --data-root "$DATA" --penet "$PENET" --cache "$CACHE" --max-frames 16
python -B -m tools.experiments.second_stage1.run --data-root "$DATA" --cache "$CACHE" --out "$OUT/smoke" --max-frames 16
```

确认 Strict C2 load、Strict load OK 和 smoke/summary.json 中 status 为 complete、预测非空。子集不报正式 AP。用同一缓存接着跑完整验证集。

```bash
python -B -m tools.experiments.second_stage1.cache --data-root "$DATA" --penet "$PENET" --cache "$CACHE" &&
python -B -m tools.experiments.second_stage1.run --data-root "$DATA" --cache "$CACHE" --out "$OUT/full"
```

cache 保存 352×1216 float32 相机 Z（米），3769 帧约 6.0 GiB。支持断点续跑，校验清单和数组。若更换数据内容或预处理实现，请另建缓存。两步用不同进程，显存无需同时容纳两个网络。run 要求全新结果目录。只做深度统计时可给 run 加 --depth-only，改用另一个 --out。完整检测已包含深度统计，无需先单独运行。

## 输入与对照

- cache 只读 RGB、原始扫描、标定和帧号。按阶段 0 的规则在完整扫描上恢复环序，从 0 起每四环取一环。仅用保留环投影，按实际 P2 齐次投影四舍五入，同像素取最近正相机 Z。RGB 与深度底部居中裁剪。网络几何通道沿用原版训练的固定 K 与坐标编码。旧 VirConv 导出器的左上裁剪和采样不参与比较。只允许恢复缺失的三个固定 CSPN 核，允许忽略两层已知训练专用参数，其他缺失或形状错误终止。
- run 先取原 SECOND 视场、体素范围与 E1 环相位。B0 为原 16 线。只在被抽掉的点中挑选位于 Car 真值框内、Patchwork++ 非地面、位于裁剪区、投影像素无输入回波且在完整扫描中是最近回波的点。同像素只留一个。不能完全消除相机与 LiDAR 视差遮挡。
- P1/O1 仅补中心水平距离 ≥40 米车辆，P2/O2 补 [20,40) 米，P3/O3 补 ≥20 米。P 读取对应像素的 PENet 预测 Z，沿原始亚像素射线移动到预测深度。O 在完全相同的有效采样位置恢复真实点。预测非正则两边不补，预测移出体素范围只从 P 剔除并记 clipped，绝不按预测误差或是否仍在车辆框内筛点。
- 两边均保持输入点原始强度，新增点强度为零。按原扫描顺序合并成单个 N×4 XYZI 数组，送入同一冻结 SECOND，不走 VirConv 虚拟点分支。采样位置和车辆归属使用了额外信息，属于 Oracle 位置诊断，不能当作自主生成的检测性能。O 组与阶段 0B 的 F 组有可见性和强度差异，应在本轮配对比较。

## 结果

- comparison.csv 对照 B0、P、O 的 Car Moderate 3D AP_R40 和召回率。B0 应对照上一阶段 F0（56.7283）。各组 txt 是 KITTI 报告，pkl 为原始预测。summary.json 包括权重摘要、预测数量、分桶及状态。召回为分数 ≥0.1、三维 IoU ≥0.7 的阶段 0 辅助诊断，按补点前的框内点数分组。
- points.csv 的 targets、visible、valid、clipped、added 分别是候选数、通过可见性检查数、有正预测数、越界数、最终补入数。均在体素化之前记录。
- depth.json 包含 scene（检测视场与体素范围内留出回波）、mid、far、both 的深度误差。仅在有效预测上计算，单位米，coverage 为 valid/targets。阈值占比为 0 到 1。不是 KITTI DC 官方全图评价。
- instances.csv 按实例给出预测 Z 减观测 Z 的均值和去均值残差 RMS。仅在有效参考点 ≥2 的实例上分解，按点加权满足 ge2_rmse_m² = offset_rms_m² + residual_rms_m²。instance_mae_of_mean_m 为各实例平均误差绝对值的等权平均。单点实例不能判断内部结构。该分解不能直接等同于阶段 0B 人工高斯噪声。
