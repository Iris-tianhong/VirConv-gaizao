# SECOND 阶段 0 远车补点实验

在 VirConv 根目录使用现有 CUDA 环境，按原始 KITTI 3769 帧 val 顺序运行。只需同步本目录和 pretrained/second_7862.pth。无需安装第二套 pcdet。模型结构和配置参考本地 PointPainting-main/detector 内 OpenPCDet 的 SECOND，沿用 VirConv 体素化、骨干、解码和 NMS。三类推理，评测 Car。固定权重、单帧、无 TTA、无虚拟点分支、无 WBF、无稀疏 anchor 筛选。独立投影预测框，避免 VirConv 导出器对小框高度的修改。

数据根目录需要 ImageSets/val.txt、kitti_infos_val.pkl、training/velodyne、training/calib。E2、E3、E4 还需要 training/ground_patchworkpp/<帧号>.npz，ground_mask 必须是与原始点顺序一致的布尔数组。E0、E1 不需要地面缓存。

## 运行

每次使用新的输出目录。先检查环境、权重严格加载、前向和分组，再单独跑 E0 并核对原始 64 线表现，最后跑余下四组。

```bash
DATA=/mnt1/litianhong/kitti
OUT=/mnt1/litianhong/virconv_outputs/second_stage0
export CUDA_VISIBLE_DEVICES=0
python -B -m unittest tools.experiments.second_stage0.test_geometry -v
python -B -m tools.experiments.second_stage0.run --data-root "$DATA" --out "$OUT/smoke" --max-frames 16
python -B -m tools.experiments.second_stage0.run --data-root "$DATA" --out "$OUT/reference" --groups E0
cat "$OUT/reference/E0.txt"
python -B -m tools.experiments.second_stage0.run --data-root "$DATA" --out "$OUT/oracle" --groups E1 E2 E3 E4
```

省略 --groups 一次运行五组。子集只验证流程，不报正式 AP。确认 Strict load OK 显示 163 个状态项，检查 summary.json 的 status 为 complete、预测数量非零。E0.txt 第一段 Car AP@0.70 的 3d 中间值是 Moderate R11，另有 AP_R40。不要将历史 78.62 直接与 R40 比较。基线明显异常先排查，勿直接解释后续差值。

## 五组定义

先在完整原始扫描按方位角过零恢复扫描环，后取左相机视场及 SECOND 体素范围，保留原始顺序与反射强度。距离均为 LiDAR 水平距离。

- E0 使用原始扫描。
- E1 从环 0 开始每 4 环保留 1 环。扫描不完整时只对实际存在的环做同样抽取，见 partial_scans。模拟结果不代表真实 16 线设备。
- E2 在 E1 上补回中心距离至少 40 m 的 Car 标注框内被抽掉的非地面点。车身边缘允许处于 40 m 以内。
- E3 在 E1 上补回距离至少 40 m、位于有效三维标注框外的 Patchwork++ 地面点。地面包含非行车路面，不能等同于道路语义真值。该组只衡量直接补地面点，补点数与 E2 不相等。
- E4 在每帧每 5 m 距离段，从被抽掉的全部点中无放回随机抽取与 E2 同数量的点，允许抽中车辆。种子为 1024 加帧号。匹配的是体素化前点数。

E2–E4 使用额外信息，仅作 Oracle 诊断。E2 对 E1 看远车真点收益，E2 对 E4 看同数量下定位补点的价值，E3 对 E1 看地面增量。全组均不重新训练，存在输入分布变化。

## 结果

每 100 帧打印进度。points.csv 记录视场和范围过滤后的点数、补点数与原始环数。每组 pkl 保存预测，完整验证集 txt 给出 KITTI 结果。summary.json 的 metrics 中查看 Car_3d/moderate_R40。diagnostics 采用得分至少 0.1 的 Car 预测，按得分降序与全部 Car GT 做 3D IoU 至少 0.7 的一对一配对。按距离、补点前 E1 框内点数、40 m 以上点数分组，报告 GT 数、命中数、召回和匹配目标的三维中心平均欧氏误差（米）。moderate 是匹配后筛选 GT 的辅助统计，未执行 KITTI 忽略规则，不替代正式 AP。
