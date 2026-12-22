# Voxel R-CNN 纯 LiDAR Car · BEV 第一轮 E01–E03

增量包用于已能跑 G0/G2 的 VirConv，依赖原有 voxel_rcnn、已兼容服务器 PyTorch 的 checkpoint.py、pretrained/voxel_rcnn_car_84.54.pth 和 spconv2。只增加 bev 子目录。使用可信的本地权重和缓存。

```bash
conda activate spconv2
cd ~/VirConv
python -m zipfile -e voxel_bev_round1.zip .
export CUDA_VISIBLE_DEVICES=0
export DATA=/mnt1/litianhong/kitti
export MINI=/mnt1/litianhong/kitti_mini_1200_seed1024
OUT=/mnt1/litianhong/virconv_outputs/voxel_bev_$(date +%Y%m%d_%H%M%S)
bash tools/experiments/voxel_rcnn/bev/run.sh "$OUT"
```

按 original、base、lol、overlock、lsnet 顺序先各做 100 步冒烟和 2 帧推理检查，再独立重置各组初筛。只用 mini 训练帧与相应 GT 库，使用完整验证集。复用原 OUT 可从上个轮末继续。训练帧顺序和优化器步数会核验。每 25 步输出日志。

每组先严格加载同一权重，再重建 BEV，冻结 3D 骨干及其 BN，微调 RPN、RoI 头。original 是重置 BEV 的原损失对照，base 和三个迁移组均把 RPN 定位权重从 2 提到 2.5，RoI Corner 从 1 提到 1.5。先比较 base 与 original，再用 base 评价架构。各组均使用预训练检测器，不能称为仅用 mini 从零训练。

AdamW 的 BEV、RPN、RoI 峰值学习率分别为 0.003、0.0003、0.0001。权重衰减 0.02，梯度裁剪 10。固定 seed 666，batch 4，每轮 300 步。以 20 轮为总周期，前 300 步预热，接余弦下降。默认第 6 轮停止，以下例子只续训 base 和 lol 到第 20 轮，第 12 和 20 轮分别评测。按结果替换组名。

```bash
python -B -u -m tools.experiments.voxel_rcnn.bev.run --data-root "$DATA" --mini "$MINI" --out "$OUT/full" --until 20 --groups base lol
```

查看 full/comparison.csv 的 moderate 列，即 KITTI Car 3D AP_R40 IoU 0.70。rpn70 和 refined70 是全 Car 的候选框和精修框覆盖率。recall_from_0、20、40 分别对应前向 0–20、20–40、40 米以上的逐车诊断召回。eval_ms_frame 含读取、预处理、推理、投影和结果采集。各组 latest.pth 用于续训，评测轮保存完整 model.pth、predictions.pkl、metrics.txt 和逐车表。

## 移植来源与改动

- [LOL](https://github.com/leomqyu/Light-OverLoCK) 的 models/lol.py。保留 RepDWConv、MKA、两级 OFJA 及残差交互，缩减深度，联合注意力在池化后运行，保留高分辨率支路。
- [OverLoCK](https://github.com/LMMMEng/OverLoCK) 的 models/overlock.py。保留 RepConv、上下文投影和两级动态卷积，用 PyTorch 实现边界内移的邻域聚合，省去 NATTEN。Apache 2.0 见 LICENSE。
- [LSNet](https://github.com/THU-MIG/lsnet) 的 model/lsnet.py 和 model/ska.py。保留 T 版通道和深度 [0,2,8,10]，使用矩形相对位置偏置及等价的分组滑窗聚合，省去 Triton。

均替换整个 BaseBEVBackbone，去掉 RGB stem 和分类头，共用双尺度输出适配，保持 256×200×176。未引入图片权重。适配版与原图像模型的指标不能直接对比。
