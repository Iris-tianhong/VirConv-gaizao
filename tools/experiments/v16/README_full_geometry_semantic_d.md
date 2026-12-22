# D 完整训练集实验

使用 KITTI train 3712 帧 / val 3769 帧，不使用 trainval 参与训练。
沿用 mini A 的 effective_config.yaml、原始增强、batch size 4、seed 666、原始采样及 OneCycle，训练 60 轮。
从头训练 D，不续训 mini 权重；完整数据增加每轮更新次数，OneCycle 随完整训练步数展开，参数不变。
使用 tools/train.py：第 1–25 轮不验证，第 26/28/30/32/34/36/38/40 轮验证，第 41–60 轮每轮验证，共 28 次。
每轮保存 checkpoint_epoch_N.pth，按原入口默认保留最近 30 个；另外独立保留 ckpt/best.pth，按 Moderate AP_R40 选择。
train_kitti_mini2.py 已撤回完整数据集相关改动，保留原 mini 功能。

## 服务器执行

同步 tools/train.py、tools/train_utils/train_utils.py 和 tools/cfgs/models/kitti/VirConv-T_D_full.yaml。D 模型和缓存导出器沿用已完成 mini D 的版本。
在仓库根目录、原训练环境中执行以下 Bash 命令。所有命令成功后再进入下一步。

```bash
set -e
DATA=/mnt/sdb1/jiangjiazheng/kitti

# 两类缓存必须覆盖完整 train + val；保留 mini 缓存，另存 full 目录。
# 输入仍是原始 H x W x 19 语义概率、原始虚拟点及标定。
# 导出器会先检查所有输入是否存在；缺失时先补齐相应帧。
python -m tools.experiments.export_road_geometry \
  --split-root "$DATA/training" \
  --probabilities "$DATA/training/semantic_probabilities" \
  --output "$DATA/training/road_geometry_full" \
  --frame-list "$DATA/ImageSets/train.txt" "$DATA/ImageSets/val.txt"

python -m tools.experiments.export_virtual_semantic \
  --split-root "$DATA/training" \
  --probabilities "$DATA/training/semantic_probabilities" \
  --output "$DATA/training/virtual_semantic_full" \
  --frame-list "$DATA/ImageSets/train.txt" "$DATA/ImageSets/val.txt"

python -m tools.train \
  --cfg_file tools/cfgs/models/kitti/VirConv-T_D_full.yaml \
  --extra_tag full_geometry_semantic_d_seed666 \
  --output_dir /mnt/sdb1/jiangjiazheng/virconv_outputs/full_geometry_semantic_d/seed666 \
  --workers 4 --scheduled_eval
```

配置从 mini D 的实际 effective_config.yaml 复制，仅替换完整数据 infos、GT 数据库和缓存路径，并移除旧机器的 ROOT_DIR/LOCAL_RANK。增强、模型和优化器参数不变。DATA_PATH 默认是上述服务器路径；更换数据位置时同时修改两个缓存路径。

上述命令输出到 `/mnt/sdb1/jiangjiazheng/virconv_outputs/full_geometry_semantic_d/seed666/`，权重、日志、TensorBoard 和验证结果均在其中。`--output_dir` 直接指定实验目录，不再追加 extra_tag；相对路径以当前工作目录为基准。
省略该参数时沿用仓库默认目录 `output/cfgs/models/kitti/VirConv-T_D_full/full_geometry_semantic_d_seed666/`。
启动时检查日志训练/验证帧数为 3712/3769、验证日程正确；训练期间 metrics.jsonl 应只有上述 28 个验证轮次。
完成后下载 best.json、metrics.jsonl、log_train_*.txt 和保存的 YAML；最佳权重为 ckpt/best.pth。
不传 --scheduled_eval 时，train.py 原来的训练后验证流程保持不变。

## 中断恢复

使用相同命令及输出目录，原 train.py 会自动恢复该目录中最新的 checkpoint_epoch_N.pth；继续使用 --scheduled_eval。
指定 --output_dir 时，新实验使用新的输出目录；省略该参数时使用新的 extra_tag。此处沿用原入口的恢复机制，不承诺逐位复现不中断训练。

## 结果解释

mini 最佳 Moderate AP_R40：A=88.2070，B=88.2796，C=88.2255，D=88.2605（epoch 43）。
这些单次实验差距很小，目前不能证明双分支稳定优于单分支。
完整 D 应与同一 3712/3769 划分、相同训练配置的完整 A 比较，不能直接用 mini A 判定模块收益。
已有匹配的完整 A 时直接复用；没有时再安排完整 A 对照，无需重跑 mini A。
对照应采用相同的第 26/28/.../40 和 41–60 轮最佳模型选择范围。
