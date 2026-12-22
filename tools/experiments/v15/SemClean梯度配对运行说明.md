# G1-SemClean 道路梯度配对实验

从同一份已保存的 G1-SemClean `effective_config.yaml` 生成两份配置，使用原来的语义清洗标签、Mean pooling、Ground Loss 权重 0.05 和 VirConv-T 优化设置。两组从头训练，配置只切换 `GROUND_DETACH_FEATURES`。全模型梯度裁剪继续使用原设置，Ground Head 的梯度仍参与裁剪。

两组使用相同初始化、采样顺序及 worker 随机种子。每个训练步的模型随机数也单独设种子。训练入口在 GPU 转换前记录帧 ID 和输入 SHA256，覆盖增强后的数值数组、GT、地面标签和标定矩阵。Detach 逐步与 SemClean 核对，发现不同立即报错。实际首个有效 batch 会保存 Ground 梯度连接检查。

## 上传和运行

将以下文件同步到服务器项目中同名路径。若服务器缺少上一轮 B1-Detach 的模型改动，一并同步 `pcdet/models/detectors/ground_head.py` 和 `pcdet/models/detectors/voxel_rcnn.py`。若 v14 诊断代码仍放在服务器旧的 `tools/experiments/g2`，按下列路径同步。

- `tools/train_kitti_mini2.py`
- `tools/experiments/v14/g2/diagnose.py`
- `tools/experiments/v14/g2/diagnostic_metrics.py`
- `tools/experiments/v15/semclean_pair.py`
- `tools/experiments/v15/semclean_pair_training.py`
- `tools/experiments/v15/test_semclean_pair.py`（运行 CPU 测试时使用）

在服务器的 VirConv 根目录执行。先做预检，分别跑两轮，每轮两个 batch，然后用验证集前 8 帧检查两组推理与输出。预检不计算正式 AP。

```bash
conda activate spconv2
EXP=/mnt/sdb1/jiangjiazheng/virconv_outputs
DATA=/mnt/sdb1/jiangjiazheng/kitti
SUBSET=/mnt/sdb1/jiangjiazheng/kitti_mini_1200_seed1024

python -m unittest tools.experiments.v15.test_semclean_pair

CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.v15.semclean_pair \
  --semclean-config "$EXP/v14/g1_semclean_mini/effective_config.yaml" \
  --data-root "$DATA" --subset-dir "$SUBSET" \
  --out "$EXP/v15/semclean_pair_smoke" --smoke
```

预检根目录的 `protocol.json` 显示 `status: complete` 后，运行正式实验。正式实验每组 60 轮、每轮 300 步，使用 3769 个验证帧和同轮次 `last.pth`。输出目录必须是新目录。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.v15.semclean_pair \
  --semclean-config "$EXP/v14/g1_semclean_mini/effective_config.yaml" \
  --data-root "$DATA" --subset-dir "$SUBSET" \
  --out "$EXP/v15/semclean_pair_seed666" --seed 666
```

## 结果回读

- 根目录 `protocol.json` 汇总第 60 轮及 41–60 轮平均的 Moderate AP、50–70.4 米全部 Car 的 3D 净命中，以及共同 BEV 命中车辆的 Z MAE 差，差值统一为 SemClean 减 Detach。正的命中差和负的 Z MAE 差对应保留梯度的一组更好。
- `evaluation/paired_detection.csv` 保留距离分组、净命中构成和配对误差。沿用第 60 轮诊断的原 TTA/WBF、score≥0.4、GT 前向 X 和 IoU≥0.7 口径。Moderate AP 来自训练入口的原 KITTI 验证。
- 两组的 `paired_initial.json`、`paired_batches.jsonl`、`paired_gradients.json` 和 `metrics.csv` 可核对初始化、每步输入、梯度检查和训练曲线。评估前后会核对 checkpoint SHA256，并在同一环境额外回放前 8 帧，记录预测有差异的帧。回放只检查这 8 帧。

下载根 `protocol.json`、`evaluation/paired_detection.csv`、两组的 `paired_*.json*` 和 `metrics.csv` 即可进行第一轮判断。

若训练都已完成而评估进程失败，可在新目录用现有两个 `last.pth` 单独补跑评估。

```bash
PAIR="$EXP/v15/semclean_pair_seed666"
CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.v14.g2.diagnose \
  --comparison semclean_detach --runs "$PAIR/semclean" "$PAIR/detach" \
  --data-root "$DATA" --subset-dir "$SUBSET" \
  --out "$PAIR/evaluation_retry"
```
