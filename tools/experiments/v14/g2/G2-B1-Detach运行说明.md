# G2-B1-Detach：直接辅助梯度的配对训练对照

空间打乱已完成：两类输入的空间排列及配对关系影响 Ground 预测。现在要验证 Ground 对 Backbone 的直接梯度是否对检测有净贡献，不再提高 Ground Head 精度或改检测头。

## 修改范围

新增配置 `MODEL.GROUND_DETACH_FEATURES: true`。未配置时默认 false，原 G1、SemClean、B1 继续走原路径。

只在 Ground Head 内将池化后的 Mean Feature `detach()`，再按原方式拼接 Z Mean / Std。不会原地修改 sparse.features，检测分支仍使用原来的可微特征。Ground Head 继续训练，`L = L_RPN + L_RCNN + 0.05 * L_ground` 保持不变。

参数数量、形状、初始化及 CPU RNG 状态均不变。开关不是 checkpoint 参数，加载时必须使用对应的 effective_config；不能只凭 pth 文件判断 detach 模式。

首次有效 batch 的 Ground 梯度检查仍执行：head 非零有限梯度；vir_conv1/2/3 和真实分支必须完全没有 Ground 梯度连接。日志新增 `ground/detach_features=1`、各组 `ground/grad_connected_*`。原非 detach 模式仍要求虚拟三层 Ground 梯度非零。

## 上传文件

从本地项目上传到服务器同名相对路径，无需打包：

1. `pcdet/models/detectors/ground_head.py`（修改）
2. `pcdet/models/detectors/voxel_rcnn.py`（修改）
3. `tools/cfgs/models/kitti/VirConv-T-G2-B1-Detach.yaml`（新增）
4. `tools/experiments/g2/test_detach_ground.py`（新增）
5. `tools/experiments/g2/G2-B1-Detach运行说明.md`（说明，可选）

新 YAML 继承服务器已有 `/mnt/sdb1/jiangjiazheng/virconv_outputs/v14/g2_b1_mini/effective_config.yaml`，仅增加 detach=true。保留该基准文件和原实验目录。

## 预检

在 `~/VirConv` 项目根目录、原 `spconv2` 环境：

```bash
conda activate spconv2
python -m unittest tools.experiments.g2.test_detach_ground tools.experiments.g2.test_height_pooling tools.experiments.g2.test_diagnostics tools.experiments.g2.test_shuffle_ground
python -m tools.experiments.g1.check_head

python - <<'PY'
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
base = cfg_from_yaml_file('/mnt/sdb1/jiangjiazheng/virconv_outputs/v14/g2_b1_mini/effective_config.yaml', EasyDict())
new = cfg_from_yaml_file('tools/cfgs/models/kitti/VirConv-T-G2-B1-Detach.yaml', EasyDict())
assert new.MODEL.GROUND_DETACH_FEATURES is True
assert new.MODEL.GROUND_POOLING == 'mean_z_stats'
assert new.MODEL.GROUND_WEIGHT == 0.05
new.MODEL.pop('GROUND_DETACH_FEATURES')
new.pop('_BASE_CONFIG_', None)
assert new == base, 'Unexpected configuration change beyond detach'
print('PASS: only GROUND_DETACH_FEATURES changes')
PY
```

首次真实训练 batch 会执行 CUDA 计算图检查；本地 CPU 检查不等于完整 CUDA 验证。如果首次检查不通过，应保留 traceback，不能绕过检查继续训练。

## 从头训练

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_kitti_mini2.py \
  --cfg-file tools/cfgs/models/kitti/VirConv-T-G2-B1-Detach.yaml \
  --data-root /mnt/sdb1/jiangjiazheng/kitti \
  --subset-dir /mnt/sdb1/jiangjiazheng/kitti_mini_1200_seed1024 \
  --output-dir /mnt/sdb1/jiangjiazheng/virconv_outputs/v14/g2_b1_detach_mini \
  --batch-size 4 --seed 666 --workers 4
```

不要添加 `--resume`，也不要从 B1 的已训练 last/best 开始。这里需要同初始化、同训练协议的从头配对控制。新目录必须不存在；不覆盖 B1 或原诊断输出。

维持原标签、1200训练/3769验证、60轮、300更新/轮、累积1、原 Adam OneCycle、Ground权重0.05。随机设置与原 B1 相同；这不保证 GPU 运算逐位一致，服务器环境或数据变化也可能影响严格复现。

全模型梯度裁剪阈值10保留。Ground Head 梯度仍参与原全局裁剪，因此“切断直接辅助梯度”不等于排除所有优化器层面的间接交互。改变裁剪方式会引入额外实验变量，本轮不改。

## 完成标准与分析

- effective_config 中 `GROUND_DETACH_FEATURES=true`；其余配置对照原 B1 不变。
- 首次有效 batch：head Ground 梯度正常；虚拟/真实 Backbone 的 Ground connected 数为0。
- 训练完成60轮、18000次更新，有完整 last、best、epochs.jsonl、metrics.csv 和日志。
- 比较双方第60轮、后20轮趋势、相同验证日程选出的 best，以及之后相同口径的远距检测统计。
- Detach 的 Ground MAE 好坏本身不是检测净贡献判据。

`diagnose.py` 默认仍是 SemClean→B1 入口。新增 `--comparison b1_detach` 用于 B1→Detach，默认仅执行 detection，拒绝复用原非 detach 梯度断言。该模式要求输入和模型配置匹配，唯一模型差别为 detach 开关；输出分别写入 b1、detach 子目录，配对表为 Detach-B1。

训练结果分析后，上传更新的 `tools/experiments/g2/diagnose.py` 和 `tools/experiments/g2/test_diagnostics.py`，用现有 checkpoint 补远距评估：

```bash
python -m unittest tools.experiments.g2.test_diagnostics

CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.g2.diagnose \
  --comparison b1_detach \
  --runs /mnt/sdb1/jiangjiazheng/virconv_outputs/v14/g2_b1_mini \
         /mnt/sdb1/jiangjiazheng/virconv_outputs/v14/g2_b1_detach_mini \
  --data-root /mnt/sdb1/jiangjiazheng/kitti \
  --subset-dir /mnt/sdb1/jiangjiazheng/kitti_mini_1200_seed1024 \
  --out /mnt/sdb1/jiangjiazheng/virconv_outputs/v14/g2_b1_vs_detach_last
```

可以先在新 smoke 目录添加 `--eval-frames 8` 检查 CUDA 路径，通过后再用上面的新目录全量评估。保持 checkpoint=last（默认），双方都是 epoch60；不要使用这次不同轮次的 best（B1=48、Detach=42）冒充同轮次对照。评估的匹配、阈值、TTA/WBF、共同命中误差口径与原诊断相同，仅比较模型对变为 B1/Detach。

新增配对模式通过本地测试及实际保存配置校验；包含原回归共30项测试通过。真实数据 CUDA 评估尚未在本地执行。

可先对照已有 seed666 B1；若差异值得追踪，再在一致环境做独立配对种子确认。不把单种子微小 AP 波动解释成稳定正/负迁移。

下载整个 `g2_b1_detach_mini` 即可继续分析，不需要额外下载大型语义概率图或重新生成标签。

## 本地已验证

- 28项 CPU 测试通过：新增 detach 连接检查、联合损失保留检测梯度、head梯度/前向相等、初始化/RNG/权重兼容，以及旧诊断与空间打乱回归。
- 原 G1 独立 CPU 检查通过（支持掩码、空batch、原梯度隔离）。
- 真实 B1 第60轮 Ground Head 权重严格加载，合成输入下前向 loss 完全相同；原模式有特征梯度，detach模式无连接。
- 新配置相对保存 B1 仅增加一个开关；Python 编译通过。

完整网络 CUDA 训练尚未运行，本地缺少 spconv，服务器首次有效 batch 的检查是实际训练路径的验证边界。
