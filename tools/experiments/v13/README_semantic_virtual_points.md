# VirConv-T 虚拟点语义实验

## 计划与完成标准
1. 使用已有 BiSeNetV2 权重离线导出原图尺寸 H×W×19 概率；检查原图叠加图、类别分布和权重来源。
2. 使用现有 KITTI 标定映射已有虚拟点；检查像素边界、相机后方点、真实点置零以及模态标记。合成测试已覆盖这些情况。
3. 同一训练划分、种子和训练轮数比较 Semantic-Baseline / Road / Multi；记录 Car AP_R40、距离分组结果、显存和速度。增加语义类不等于修改检测目标类别。
4. 只有效果可复现后，再研究道路几何可靠性或融合权重；本次没有实现这些扩展。

## 实现约定
保留原有 XYZ、intensity、RGB、modality 八列，再插入语义，最后重复 modality 供数据集分支划分。编码器分别读取前 9/14 列，丢弃末尾重复标记。真实点增加零通道，因此共享的输入维度也扩大；旧 checkpoint 的首层形状不兼容，应使用一致策略重新训练对照实验。
Road 是给所有虚拟点附加道路概率，并非仅保留道路点。Multi 顺序为 Road/Car/Person/Rider/Bicycle/Other，对应 Cityscapes trainId 0/13/11/12/18/剩余类。相机后方和视野外点保留但语义置零。
当前输入必须是原始 Nx8 文件。没有假设文件包含 UV，采用工程现有 Calibration.lidar_to_img 重投影。不得使用已增强坐标生成缓存。输入概率必须与 image_2 原图同尺寸，不能使用彩色可视化图或类别 ID 图。

参考了两个本地 PointPainting 的投影/查询流程；master 的固定图像尺寸和硬标签处理不适合直接复制。本导出器复用 master 的模型和 KITTI 预处理（包括其 BGR 输入约定），严格加载 checkpoint['bisenetv2']，插值 logits 后 softmax。使用者须确认权重确实采用该预处理和 trainId。

## 命令（项目根目录，替换实际路径）
```powershell
python tools/export_semantic_probabilities.py --reference E:/litianhong/PointPainting-master --weights PATH/BiseNetv2_150.pth --images DATA/training/image_2 --output DATA/training/semantic_probabilities

python tools/paint_virtual_points.py --points DATA/training/velodyne_depth --probabilities DATA/training/semantic_probabilities --calib DATA/training/calib --output DATA/training/velodyne_depth_semantic_road --mode road

python tools/paint_virtual_points.py --points DATA/training/velodyne_depth --probabilities DATA/training/semantic_probabilities --calib DATA/training/calib --output DATA/training/velodyne_depth_semantic_multi --mode multi

python tools/experiments/v13/test_paint_virtual_points.py
```
```powershell
生成所需文件
python tools/experiments/v13/export_semantic_probabilities.py \
  --reference /home/litianhong/VirConv \
  --weights /home/litianhong/VirConv/BiSeNetv2/checkpoints/BiseNetv2_150.pth \
  --images /mnt1/litianhong/kitti/training/image_2 \
  --output /mnt1/litianhong/kitti/training/semantic_probabilities

python tools/experiments/v13/paint_virtual_points.py \
  --points /mnt1/litianhong/kitti/training/velodyne_depth \
  --probabilities /mnt1/litianhong/kitti/training/semantic_probabilities \
  --calib /mnt1/litianhong/kitti/training/calib \
  --output /mnt1/litianhong/kitti/training/velodyne_depth_semantic_road \
  --mode road

python tools/experiments/v13/paint_virtual_points.py \
  --points /mnt1/litianhong/kitti/training/velodyne_depth \
  --probabilities /mnt1/litianhong/kitti/training/semantic_probabilities \
  --calib /mnt1/litianhong/kitti/training/calib \
  --output /mnt1/litianhong/kitti/training/velodyne_depth_semantic_multi \
  --mode multi

运行
CUDA_VISIBLE_DEVICES=0 python tools/train_kitti_mini2.py \
  --cfg-file tools/cfgs/models/kitti/VirConv-T-Semantic-Multi.yaml \
  --data-root /mnt1/litianhong/kitti \
  --subset-dir /mnt1/litianhong/kitti_mini_1200_seed1024 \
  --output-dir /mnt1/litianhong/virconv_outputs/v13/run_2 \
  --batch-size 1 \
  --accumulation-steps 4 \
  --workers 4 \
  --seed 666 \
  --virtual-sampling original \
  --lr-schedule original
```



三个配置位于 tools/cfgs/models/kitti/VirConv-T-Semantic-{Baseline,Road,Multi}.yaml；通过项目现有训练入口选用，DATA_PATH 指向实际数据。所有对照均关闭 gt_sampling、da_sampling 和 random_local_pyramid_aug，避免旧数据库维度不匹配及金字塔交换修改语义值。不能直接把这些对照与开启上述增强的历史基线比较。未来开启数据库采样必须重新生成带语义的数据库并同步 NUM_POINT_FEATURES（含末尾标记）。

## 验证边界
当前仅完成合成点映射测试和语法检查；尚未完成实际权重推理、真实帧视觉检查、CUDA 前向/训练或 AP 测量。不能据此宣称检测性能提升。概率缓存约每像素 38 字节，应先小批量验证，再生成全量。脚本拒绝覆盖已有结果。
