# S0 独立 Batch=2 配方（4090，seed=1024）

入口：`python -m tools.experiments.v10.train_s0_screening_bs2`。
旧 `train_s0_screening.py`、模型/数据增强代码和原 YAML 均未修改，仍可运行 BS1。
新入口只在内存里替换优化配置，不读取旧 BS1 P6C 协议，不沿用旧训练 optimizer state。

## 为什么调整

旧 `adam_onecycle` 使用 Adam + 手动解耦权重衰减，60 epoch 的前 40% 用于升 LR，
约 epoch24 达到 0.01，同时 beta1 在 0.95/0.85 间变化。
已有四组曲线的共同中期低谷与此相符，但没有足够证据认定学习率是 AP 下降的唯一原因。
上一轮原生 PR 分解还发现 A 多一个有效 R40 尾部项；不能将全部 AP 差归因于优化失败。

本轮采用原生 `torch.optim.AdamW`、固定 beta1、短 warmup + 单次余弦下降：
减少长时间升温和高 LR 扰动。这是待验证的新配方，LR 数值并非已证明最优；
不修改检测 loss、proposal、NMS、分数阈值或冻结的扩展半径。

| 配置 | 本轮 |
|---|---|
| Seed | 1024（不增加种子） |
| 训练 batch | 单 GPU 真实两帧，梯度累积=1 |
| 优化器 | AdamW，betas=(0.9, 0.99)，eps=1e-8 |
| 权重衰减 | 0.01，作用于所有有梯度的参数，含 bias/BN |
| 学习率 | 前3 epoch：0.0003 → 0.003；随后余弦下降，最终0.00003 |
| 梯度裁剪 | 全模型范数10 |
| 精度 | FP32，关闭 PyTorch matmul/cuDNN TF32 |
| Epoch | 60；3712帧时每轮1856次更新，总111360次 |
| 训练体素上限 | 每帧 A=16k；B/C/D=24k |
| 验证 | BS1，原生3视角；每帧中心40k，扩展后60k |
| 主比较 | 固定 epoch60；同配方下 B-A、C-B、D-B |

同时改变 batch、优化器实现、LR/动量日程和硬件，因此新旧结果是“整套训练配方”比较，
不能单独证明 AdamW 或 batch 的因果作用。A/B/C/D 必须全部重训并使用相同初始权重。
增加 batch 后不机械翻倍学习率；60 epoch 的样本遍历数保留，但更新次数减半。
固定同一 seed 也不承诺跨 GPU、PyTorch 版本逐位复现。

AdamW 与余弦退火定义见 [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)、
[PyTorch CosineAnnealingLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html)。
本入口用全局 optimizer step 计算 LR，明确包含首尾值，恢复时不重启 warmup，不调用旧 OneCycle。

## 上传哪些文件

推荐上传已打包的 `output/v10/s0_bs2_server_bundle.zip`，在新服务器的 VirConv 项目根目录解压。
包中包括整个 `tools/experiments/v10` 的 `.py`、两份 README、当前模型/数据 YAML、
`output/v10/s0_p/frozen_lookup.json`，以及逐文件 SHA256 清单。没有结果、训练权重或缓存。
保留整个 v10 目录只是为了避免漏掉共享模块；旧 G1A/G1B 程序不会在训练时执行。

如手工选择，训练/比较入口及其依赖至少包括：

```text
tools/experiments/v10/
  __init__.py
  train_s0_screening_bs2.py       # 新训练入口
  compare_s0_screening.py        # 已兼容 BS2，并拒绝混合新旧配方
  train_s0_screening.py          # 共用评估/采样器恢复函数；保留旧 BS1 入口
  s0_dataset.py
  group_trace_s0.py
  ray_expansion_s0.py
  run_s0_train_capacity.py
  run_s0_geometry_check.py
  run_s0_group_check.py
  run_s0_gpu_smoke.py
  calibration_g1b.py
  build_gt_manifest.py
  export_g1a.py
  evaluate_s0.py
```

`test_s0_screening_bs2.py`、原测试及其他分析脚本也已包含在推荐压缩包内，便于后续验证/诊断。
**此包不是完整 VirConv 项目。** 新服务器还需要当前完整的 `pcdet` 源码、项目包目录和编译扩展。
如新服务器还没有项目，先同步当前项目源码，再覆盖此包；不要只上传一个训练脚本。
KITTI 需要原训练/验证 infos、ImageSets、calib、image_2、velodyne、velodyne_depth、
`kitti_dbinfos_train_mm.pkl` 及其引用的对象数据库文件。数据相对路径应与当前配置一致。
不需要重新下载 annotated depth，不需要迁移旧60轮训练 checkpoint 或旧 P6C 输出。

4090 支持情况取决于 PyTorch、spconv 和编译算子是否提供兼容的 cubin/PTX。
CUDA11.8 起支持 Ada 原生编译；旧版本也可能通过 Ampere cubin/PTX 兼容，不能只凭版本号判死刑。
如果更换 Python/PyTorch/CUDA 环境，请在新环境重新构建项目扩展，勿直接混用旧环境的 `.so`。
依据：[NVIDIA Ada 兼容指南](https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html)。
不要直接用项目旧 `requirements.txt` 将已配置好的新环境降级到其固定的 torch1.8.1。

## 服务器命令

先激活新服务器上能运行 VirConv 的环境。以下三个目录按实际情况填写：

```bash
PROJECT=~/VirConv
DATA=/mnt1/litianhong/kitti
OUT=/mnt1/litianhong/virconv_outputs/v10/s0_bs2_cosine
cd "$PROJECT"

# 假定压缩包已上传到项目根目录，首次解压；不要覆盖正在运行的实验代码。
unzip s0_bs2_server_bundle.zip
sha256sum -c s0_bs2_upload_manifest.sha256

LOOKUP="$PROJECT/output/v10/s0_p/frozen_lookup.json"
INIT="$OUT/smoke_A/checkpoints/initial.pth"
export CUDA_VISIBLE_DEVICES=0
python -c 'import sys, torch, spconv; print(sys.version); print("torch", torch.__version__, "CUDA", torch.version.cuda, "spconv", spconv.__version__); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'
```

只做新机器上的简短真实两帧运行检查，不重做 CPU 几何门。
A 的 `initial.pth` 在任何更新之前保存；后面的 C smoke 和四组正式训练都读取它。
smoke 后得到的训练权重不会作为正式训练起点。

```bash
python -m tools.experiments.v10.train_s0_screening_bs2 \
  --data-root "$DATA" --frozen-lookup "$LOOKUP" \
  --variant A --output-dir "$OUT/smoke_A" --smoke-iters 20 && \
python -m tools.experiments.v10.train_s0_screening_bs2 \
  --data-root "$DATA" --frozen-lookup "$LOOKUP" \
  --variant C --output-dir "$OUT/smoke_C" --smoke-iters 20 \
  --init-checkpoint "$INIT"
```

检查两个 `summary.json` 都为 `SMOKE_PASS`，日志确认为 BS2 且没有 OOM/非有限 loss/梯度。
20次 smoke 仅证明这段实际数据路径通过，不保证整个60轮绝不会遇到更高显存峰值。
如不做 smoke，也可正式 A 从随机初始化启动，再将它的 `A/checkpoints/initial.pth` 供其余组使用。

正式运行，默认保存10/20/30/40/50/60轮；以下加 `--save-tail` 另保留51–59轮：

```bash
run_s0_bs2() {
  local variant="$1"
  shift
  python -m tools.experiments.v10.train_s0_screening_bs2 \
    --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
    --data-root "$DATA" --frozen-lookup "$LOOKUP" \
    --init-checkpoint "$INIT" \
    --variant "$variant" --output-dir "$OUT/$variant" \
    --save-tail "$@"
}

run_s0_bs2 A && run_s0_bs2 B && run_s0_bs2 C && run_s0_bs2 D
```

恢复示例：重新定义上述路径变量/函数后，`run_s0_bs2 C --resume`。
它从 C 的 `checkpoints/latest.pth` 恢复模型、AdamW状态、数据/模型/CUDA RNG、DB采样器位置，
并从已完成 epoch 的下一步继续 LR。中途断电会重放未完成的一轮；不接受 BS1 checkpoint。
恢复时保留原 `--save-tail` 等设置、源码、环境与共享初始化文件。
若上一轮 checkpoint 已保存而评估失败，会先补该轮评估，再继续训练；
训练日志先于评估落盘，避免再次丢失 epoch60 loss。

四组完成后：

```bash
python -m tools.experiments.v10.compare_s0_screening \
  --runs "$OUT/A" "$OUT/B" "$OUT/C" "$OUT/D" \
  --output-dir "$OUT/comparison"
```

下载各组 `protocol.json`、`epochs.jsonl`、`summary.json`、`status.json`、整个 `eval` 目录和 comparison。
`epochs.jsonl` 新增真实 LR 首/尾/最小/最大值、各 loss 分项均值、裁剪前梯度范数均值/P90/最大值、
裁剪比例、每 batch MM voxel 数以及显存峰值；这些可支持下一轮稳定性分析。
主结论仍用 epoch60，不根据51–59轮的最优 AP 重新选择终点。

## 本地验证范围

```bash
python -m unittest tools.experiments.v10.test_s0_screening_bs2 tools.experiments.v10.test_s0_screening -v
```

覆盖真实 Python 增强/拼批源码的两帧隔离、四组 voxel/GT/帧号对应、数据 RNG 隔离、
全数据覆盖、每轮步数、LR边界/恢复、日志修复、新旧配方比较隔离。
CPU fixture 不替代实际 CUDA/稀疏卷积/AdamW 更新；本地没有 torch/spconv，GPU 测试须在4090运行。
