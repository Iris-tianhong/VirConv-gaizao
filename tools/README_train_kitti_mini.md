# VirConv-T：KITTI-1200 每轮评估、只保留最佳权重

新增入口 `tools/train_kitti_mini.py`，不修改原来的 `tools/train.py`。
将新增脚本上传到服务器项目的 `tools/` 目录，或在项目根目录解压配套的
`kitti_mini_training_bundle.zip`。已有小集目录不需要重新生成。

## 服务器命令

激活原先能够运行 VirConv-T 的 Python/CUDA/spconv 环境，再执行：

```bash
cd /path/to/VirConv

# 按服务器实际位置修改这三个路径；DATA 必须是原始完整 KITTI 根目录。
DATA=/mnt1/litianhong/kitti
MINI=/mnt1/litianhong/kitti_mini_1200_seed1024
OUT=/mnt1/litianhong/virconv_outputs/virconv_t_mini1200_best_seed666

CUDA_VISIBLE_DEVICES=0 python -m tools.train_kitti_mini \
  --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
  --data-root "$DATA" \
  --subset-dir "$MINI" \
  --output-dir "$OUT" \
  --workers 4 --seed 666
```

`OUT` 必须是新目录，不会自动加载已有权重。该命令从头训练。
原始 DATA 下必须保留 `training/velodyne_depth`、`training/calib`、`gt_database_mm` 等原有数据。
小集目录中存储的是索引，不能将 MINI 当作 DATA。
服务器路径通过参数传入，不使用 manifest 中记录的 Windows 路径。

## 原版训练配方

直接调用仓库原 `build_optimizer`、`build_scheduler` 和 `train_one_epoch`，读取原 VirConv-T YAML：

- `adam_onecycle`；最大学习率 0.01，`DIV_FACTOR=10`，起始学习率 0.001。
- `PCT_START=0.4`，`MOMS=[0.95, 0.85]`，weight decay 0.01。
- 60 epoch、单卡 batch=2；1200 帧每轮 600 步，共 36000 次更新。
- 模型结构和数据增强参数不变；两处数据库增强索引均替换成小集的受限 MM 数据库。
- 每轮训练后，对完整 3769 帧验证集执行一次原 KITTI 评估。

评估过程使用固定随机种子，评估结束恢复 Python/NumPy/PyTorch/CUDA 的主进程 RNG，
避免评估消耗下一轮训练的主进程随机数。训练种子 666 与抽样种子 1024 是两件事。

## 精度与保存规则

默认按 **Car 3D AP_R40 / Moderate，IoU=0.7** 选最佳 epoch，实际指标键为
`Car_3d/moderate_R40`。每轮仍记录评估函数返回的全部指标，包括 Easy/Moderate/Hard 的
3D、BEV、2D AP 和召回率；文本日志还保留评估器打印的结果。

只在分数严格提升时保存，首次有效评估会保存；同分保留较早 epoch。
固定文件名 `best.pth`，epoch 编号、分数与全部指标存于 checkpoint 内。
新权重先完整写入 `best.pth.tmp`，成功后原子替换 `best.pth`，原最佳权重随之被替换，
不累积历史 `.pth`。写入失败会保留旧最佳。

输出：

```text
best.pth                 # 唯一长期保留的模型 checkpoint（包含 optimizer state）
best.json                # 当前最佳 epoch、指标名和分数
metrics.csv              # 每轮精度表
epochs.jsonl             # 每轮全部指标、训练/验证耗时、历史最佳信息
train.log                # 训练配置、完整评估文本、最佳更新记录
tensorboard/             # 原训练 loss/LR + 每轮验证指标
effective_config.yaml    # 实际使用的配置与服务器路径
protocol.json            # 训练种子、划分规模、选模规则
```

临时评估预测文件在本轮评估后清理，精度记录永久保留。
仅保存最佳意味着没有 latest checkpoint；本入口不提供从最后一轮自动恢复的功能。
中断时已经完成的最佳权重仍可用于测试，最近未改进轮次的训练状态不会保存。

每轮完整验证比仅最终验证增加到 60 次验证，原先单次验证的半天预算估计不再适用。
具体总耗时以实际 `epochs.jsonl` 为准。baseline 和 idea 应共享相同划分、训练配方及最佳模型选择规则。

## 验证范围

```bash
python -m unittest tools.test_train_kitti_mini -v
```

CPU 测试覆盖数据接入不修改模型/优化器、两种增强路径替换及越界拒绝、指标有效性、
最佳文件原子替换与写入失败保留旧文件。本地没有 PyTorch/CUDA，未完成实际 GPU 训练验证。
