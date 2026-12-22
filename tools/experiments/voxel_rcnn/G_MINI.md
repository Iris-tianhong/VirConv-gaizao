# Voxel R-CNN Car · KITTI-mini 四组实验

在服务器原有 VirConv 根目录运行。沿用已编译的 pcdet 环境。发布包包含本目录和 pretrained/voxel_rcnn_car_84.54.pth。只覆盖本实验目录的同名内容，若服务器有独立修改请先保留。共享 pcdet 不变。原 evaluate.py 命令仍可独立验证。

```bash
unzip -o voxel_g_mini.zip
export CUDA_VISIBLE_DEVICES=0
export DATA=/mnt1/litianhong/kitti
export MINI=/mnt1/litianhong/kitti_mini_1200_seed1024
OUT=/mnt1/litianhong/virconv_outputs/voxel_g_mini_$(date +%Y%m%d_%H%M%S)
echo "$OUT"
bash tools/experiments/voxel_rcnn/run_g_mini.sh "$OUT"
```

- DATA 提供 training/velodyne、training/calib、gt_database 下的四维点、ImageSets/val.txt 和带标注及 num_points_in_gt 的 kitti_infos_val.pkl。沿用原库的路面处理，有全套 training/planes 时按平面放置，全部缺失时保留原始高度，部分缺失时报错。启动日志记录实际数量。
- MINI 只提供 ImageSets/train.txt、ImageSets/val.txt、kitti_infos_train.pkl 和 kitti_dbinfos_train.pkl。启动校验 1200/3769 的帧号、顺序、互斥及采样库来源。数据增强为 mini GT 采样、翻转、旋转、缩放和打乱点序，不使用额外场景交换、虚拟点或 RGB。
- 脚本先运行单测，再单独短跑四组。短跑每个微调组仅 2 次更新，每组验证 16 帧，不报 AP。短跑失败自动停止。正式实验重新加载原版权重，G0 验证一次，G0-FT、G1-A、G1-B 每轮各验证一次，合计 13 次完整验证。每个检查点每帧一次前向，同时取得所有阶段的结果。验证 batch=1，GT 仅在离线统计时使用。
- 预训练权重先核对 SHA256、稀疏卷积布局并严格加载，之后才添加分支。各组从同一原版权重独立开始。G0 不训练。其余组只训练 RoI Head 和对应新增模块，冻结其余参数及 BN。不同组按轮重置相同随机种子，比较帧序哈希。seed=666，每轮 batch=4、300 步、4 轮共 1200 步。AdamW 固定学习率，原头 1e-4，新分支 1e-3，weight decay 0.01，梯度范数上限 10。冻结的一阶段不计算训练损失。日志每 25 步更新。
- G1-A 和 G1-B 均使用 216 个网格点，2 层 4 头 Transformer、前景评分、PointNet 式最大池化和零初始化残差投影。G1-A 坐标固定。G1-B 用 MLP 预测各轴不超过候选框对应边长一半的偏移，可越过候选框。正样本 IoU > 0.55，点在匹配的 GT 框内为前景，IoU < 0.25 的候选点均为背景，其余候选忽略。几何目标取增强后 GT 内最多 128 个实测点及其在 GT 局部坐标系的左右镜像，转回当前 RoI 局部系，跳过无点目标。镜像是伪监督。G1-A 使用检测损失 + 0.2 × 点分类 BCE。G1-B 再加 0.2 × 双向 Chamfer 均值（米）。A/B 检验坐标生成和相应监督的合并收益。
- full/comparison.csv 优先看同一 epoch 的 G1-B 对 G1-A、G1-A 对 G0-FT，以及相对 G0 的整体差异。以 epoch 4 的 Car 3D AP R40 Moderate、IoU 0.70 为主，避免各组选不同最佳轮次。metrics.txt 和 summary.json 使用项目 KITTI 评测器，84.54 仅是 R11 参考值。各轮 roi.pth 只保存 RoI 头、优化器与运行元信息，配套原版权重和同组代码使用。train.json 记录更新数、帧序和损失。timing.json 包含整轮推理耗时（含读取、投影与采集）和峰值分配显存。
- 各轮 predictions.pkl 包含运行标识、最终检测和按行对应的候选框、精修框、分数、保留索引。cars.csv 是逐车表。groups.csv 汇总距离、真实点数及遮挡分组。vs_*.csv 提供逐车得失。原始分数筛选为 sigmoid 后 ≥ 0.3，最终 NMS 阈值 0.1。各阶段 coverage 指按 GT 看最大 3D IoU 达到 0.3、0.5、0.7 的占比。same_roi_after 跟踪同一条最佳候选的精修结果，refined_iou 允许重新选最佳。low_score 和 nms 只统计上一阶段还有 ≥ 0.7 覆盖的目标。weak_or_no_roi 代表一阶段最佳 IoU < 0.3 且精修未救回，并不证明没有任何候选。
- 自定义诊断按所有标注 Car 统计，无官方难度过滤。距离按 LiDAR 前向 x 分箱，超界单列。点数用 KITTI FOV 内原始回波数。最终 hit 按分数从高到低一对一匹配 IoU ≥ 0.7，未匹配且与 Van 重叠 ≥ 0.7 的检测忽略。误检跨组用 IoU ≥ 0.5 一对一关联，新增和消除数为近似统计。诊断 AP40 在 40 个召回位置插值，TP 按 GT 距离、FP 按预测距离分箱。点数和遮挡没有可定义的背景分箱，只报覆盖率、召回等。诊断指标不能替代 KITTI 官方 AP。

## 恢复

同一代码、数据、权重及设置下，再次指定原 OUT 路径执行原 bash 命令，恢复已保存的轮末检查点并复用完整预测。中断在训练轮内需重跑该轮训练，中断在验证预测落盘前需重跑该轮验证。不要将不同实验混用一个 OUT。只读取自己生成且可信的缓存。

若 13 份完整预测和训练记录均在，只重算报告可执行以下命令。仍需 CUDA 计算 IoU。

```bash
python -B -u -m tools.experiments.voxel_rcnn.run_mini \
  --data-root "$DATA" --mini "$MINI" --out "$OUT/full" --eval-only
```

