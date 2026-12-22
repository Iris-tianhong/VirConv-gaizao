# VirConv-T × FlexGlue × DFormerv2 第一批实验（A1 / A2p）运行手册

严格对应 `docs/VirConv-T_FlexGlue_DFormer_rounds.md` 第 1 轮协议。本目录只包含第一批 `A1`、`A2p` 实现及 `T0 / A1 / A2p` 统一验证与汇总工具，不涉及第 2 轮及后续模块。

## 1. 供体源码与审计信息

| 模块 | 本地参考文件及 SHA256 | 原始文件与行段 | 许可证 | 说明 |
|---|---|---|---|---|
| `ffn` / `CrossBlock` | `flexglue-8a5edab282632443.txt` (`E2A9C081BD1717E3862455F0D93EF5E8FF0866BCEB6036278A69B71DF4BFE81E`) | `flexglue/utils/modules.py` L1723–1731, L1743–1749, L1806–1829；`LICENSE` L503–526 | MIT (`Copyright (c) 2026 Computer Vision and Geometry Lab`) | 单层 4 头 `dim=64`，仅执行 `V` 查询 `R`；保留共享 `to_qk`/`to_v`/`to_out`、`qk_norm`、`message_norm`、`ffn` |
| `RectGeoPriorGen` | `dformer-8a5edab282632443.txt` (`3AC2DEC68ACE17FA3992AA800FD6B59B3837D3A98F1F94255FC5CF87E7EBE3AA`) | `models/encoders/DFormerv2.py` L62460–62557 (`GeoPriorGen`), L62624–62678 (`Full_GSA`)；`LICENSE` L1581–1604 | MIT (`Copyright (c) 2023 VCIP-RGBD`) | 适配为 `[1, 4, 64, 216]` 矩形三维 RoI 局部网格空间衰减偏置（独立叶子 `nn.Module` 确保 `w_pos` 进入 `flatten_model`） |

> 文件名后缀 `8a5edab282632443` 仅为本地文本打包摘要后缀，不作为上游 Git commit。

## 2. 单卡 RTX 4090 服务器执行命令（从项目根目录运行）

使用环境变量指定未知的服务器实际数据与输出根目录，每组独立目录，禁止自动续接其他组：

```bash
conda activate spconv2
cd "${VIRCONV_ROOT:-$HOME/VirConv}"

export KITTI_ROOT="${KITTI_ROOT:?请设置原始完整KITTI根目录，例如 /mnt/sdb1/xxx/kitti}"
export MINI_ROOT="${MINI_ROOT:?请设置kitti_mini_1200_seed1024目录，例如 /mnt/sdb1/xxx/kitti_mini_1200_seed1024}"
export EXP_OUT_ROOT="${EXP_OUT_ROOT:?请设置本次实验输出根目录，例如 /mnt/sdb1/xxx/virconv_graft_round1}"

# 0) 环境、CUDA 扩展与本地单元测试检查
python -m unittest tools.experiments.virconv_graft.test_virconv_graft -v

# 1) 32 帧工程自检（验证空邻域、跨帧、ProposalTargetLayer 采样索引、前两步梯度与权重更新、保存/恢复连续性；自检完成后自动丢弃临时权重）
CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.virconv_graft.train_graft \
  --cfg-file tools/experiments/virconv_graft/cfgs/VirConv-T-A1.yaml \
  --data-root "$KITTI_ROOT" \
  --subset-dir "$MINI_ROOT" \
  --output-dir "$EXP_OUT_ROOT/smoke32_A1" \
  --workers 0 --seed 666 --smoke-32

CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.virconv_graft.train_graft \
  --cfg-file tools/experiments/virconv_graft/cfgs/VirConv-T-A2p.yaml \
  --data-root "$KITTI_ROOT" \
  --subset-dir "$MINI_ROOT" \
  --output-dir "$EXP_OUT_ROOT/smoke32_A2p" \
  --workers 0 --seed 666 --smoke-32

# 2) A1 正式训练（从零随机初始化全网，batch=2，60 epoch / 36,000 updates；第 12/30/45/60 轮完整 3769 帧验证）
CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.virconv_graft.train_graft \
  --cfg-file tools/experiments/virconv_graft/cfgs/VirConv-T-A1.yaml \
  --data-root "$KITTI_ROOT" \
  --subset-dir "$MINI_ROOT" \
  --output-dir "$EXP_OUT_ROOT/A1_mini1200_bs2_seed666" \
  --workers 4 --seed 666 --eval-epochs 12,30,45,60

# 3) A2p 正式训练（从零随机初始化全网，batch=2，60 epoch / 36,000 updates；第 12/30/45/60 轮完整 3769 帧验证）
CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.virconv_graft.train_graft \
  --cfg-file tools/experiments/virconv_graft/cfgs/VirConv-T-A2p.yaml \
  --data-root "$KITTI_ROOT" \
  --subset-dir "$MINI_ROOT" \
  --output-dir "$EXP_OUT_ROOT/A2p_mini1200_bs2_seed666" \
  --workers 4 --seed 666 --eval-epochs 12,30,45,60
```

### 同组意外中断显式恢复（仅限同组崩溃后续跑）

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.virconv_graft.train_graft \
  --cfg-file tools/experiments/virconv_graft/cfgs/VirConv-T-A1.yaml \
  --data-root "$KITTI_ROOT" \
  --subset-dir "$MINI_ROOT" \
  --resume "$EXP_OUT_ROOT/A1_mini1200_bs2_seed666/ckpt/last.pth" \
  --output-dir "$EXP_OUT_ROOT/A1_mini1200_bs2_seed666_resumed" \
  --workers 4 --seed 666 --eval-epochs 12,30,45,60
```

### 对已有 T0 权重补跑 3769 帧距离分层与漏检分解诊断 + 三组统一汇总

```bash
# 对已有 T0 第 60 轮 checkpoint 导出同协议 3769 帧逐 GT 诊断（替换 T0_CKPT 与 T0_DIR）
export T0_DIR="${T0_DIR:?请设置已有T0实验目录}"
export T0_CKPT="${T0_CKPT:?请设置已有T0的epoch60权重路径}"

CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.virconv_graft.evaluate_graft \
  --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt "$T0_CKPT" \
  --data-root "$KITTI_ROOT" \
  --subset-dir "$MINI_ROOT" \
  --output-dir "$EXP_OUT_ROOT/T0_eval_diag_3769" \
  --batch-size 2 --workers 0 --seed 666 --save-stage-boxes

# 生成 T0 / A1 / A2p 统一审计与对照汇总表（summary.md / summary.json / comparison.csv）
python -m tools.experiments.virconv_graft.summarize_graft \
  --run "T0=${T0_DIR}@${EXP_OUT_ROOT}/T0_eval_diag_3769" \
  --run "A1=${EXP_OUT_ROOT}/A1_mini1200_bs2_seed666" \
  --run "A2p=${EXP_OUT_ROOT}/A2p_mini1200_bs2_seed666" \
  --baseline T0 --target-epoch 60 \
  --output-dir "$EXP_OUT_ROOT/round1_summary"
```
