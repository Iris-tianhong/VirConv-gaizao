# VirConv-T RoI 射线检索与中心补偿实验

复用 v17 缓存训练逐网格融合头的命令见 [逐网格训练](逐网格训练.md)。新增 `fit --head grid`，评价时自动按权重中的结构类型加载。

复用已训练的 VirConv-T、原始 KITTI 左图对应的虚拟点、真实 LiDAR 和 3D 框标签。每帧只运行一次冻结检测器。原级联按现有流程生成候选和精修框，两个实验头都在原精修框聚合之后、原 NMS 或 WBF 之前补偿中心。GT 只用于训练目标和评估。

## 两组改动

- 每个有效精修框取 `2×2×2` 网格，在原始 LiDAR 坐标系中查询。网格中心必须在图像内、附近 `0.8 m` 有实际 LiDAR 回波且能读取真实分支特征。填充框和无支持区域不产生补偿。
- 两组都从首个 TTA 分支的 `x_conv3` 读取特征。先在原始坐标系生成查询，再应用该分支的变换，最后对有效稀疏体素做三线性插值。射线组沿相机视线向远侧采样，普通邻域组沿 RoI 朝向取四个横向方向，候选数、三维位移 `0、0.75、1.5、3、6 m` 和采样高度逐项一致。两组共享原位置候选，允许查询到框外。
- 两组用同一个有拒绝选项的匹配头、相同初始化、样本、批顺序和训练预算。用原版分数筛选后的候选与现有 Car GT 的 BEV IoU ≥ 0.50 建立训练关联，用 Smooth L1 拟合沿相机水平视线的中心位移。补偿上限为 `±1 m`，输出层零初始化。无有效候选时位移严格为零。该回归目标衡量检测收益，注意力权重没有逐点深度监督。

## 运行

在已有的 VirConv Linux CUDA 环境及仓库根目录运行。`BASELINE` 指向包含 `effective_config.yaml`、`best.json` 和对应权重的原版 Car-only VirConv-T 目录。`SUBSET` 指向已有的 1200 帧训练和 3769 帧验证划分。以下 `OUT` 需要是该次实验的新目录。

```bash
BASELINE="/mnt1/litianhong/virconv_outputs/kitti-mini-baseline"
DATA="/mnt1/litianhong/kitti"
SUBSET="/mnt1/litianhong/kitti_mini_1200_seed1024"
OUT="/mnt1/litianhong/virconv_outputs/v17"

python -B -m unittest tools.experiments.ray_roi.test_ray_roi -v

python -m tools.experiments.ray_roi.run export \
  --baseline "$BASELINE" --data-root "$DATA" --subset-dir "$SUBSET" \
  --out "$OUT/cache" && \
python -m tools.experiments.ray_roi.run fit --cache "$OUT/cache" --out "$OUT/heads" && \
python -m tools.experiments.ray_roi.run evaluate \
  --cache "$OUT/cache" --heads "$OUT/heads" --out "$OUT/evaluation"
```

冒烟时使用另一个 `OUT`，给 `export` 加 `--max-frames 16`，给 `fit` 加 `--epochs 1`。冒烟会走完特征采样、两组训练和原后处理回放。正式 AP 由完整验证集运行产生。失败阶段的 `protocol.json` 保持 `running`，重试该阶段时使用新输出目录。已完成的输入阶段可继续复用。

## 结果

查看 `evaluation/summary.json` 的 `ray_vs_local`，并核对两组相对 `original` 的变化。正式评估同时保存每组原 KITTI 指标和预测。重点字段包括：

- `moderate_3d_ap_delta` 为官方 Car Moderate 3D AP_R40 差值。
- `radial_mae_delta_m` 比较同一组 40 m 以上 GT 与固定候选的沿视线误差，关联使用原版候选的分数和 BEV IoU ≥ 0.50。报告所用候选在最终去重前，三个版本使用完全相同的配对。
- `gained_iou_0_70_40m_plus`、`lost_iou_0_70_40m_plus` 和 `net` 使用原后处理后的检测框，按分数一对一匹配远距 GT。远近以真实框的 LiDAR 水平距离划分。

只需同步本目录到服务器已有的 VirConv 仓库。实验入口复用了项目 V14、V15 的数据读取、冻结回放和原 KITTI 评估代码。
