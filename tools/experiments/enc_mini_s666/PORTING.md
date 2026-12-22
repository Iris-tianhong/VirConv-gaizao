# ENC_E3 跨领域 3D 稀疏编码器移植对照说明（PORTING.md）

本文件记录 `ENC_E3`（`VirConv8xEncE3`：`LSK3DNet` 空间大核稀疏残差块 + `LitePT` 3D PointROPE 序列化分组注意力块）在 `VirConv-T` 中的官方源码溯源、原样复用组件、适应性修改及明确删除的机制。

---

## 1. 官方源码来源与校验哈希

| 供体仓库 | GitHub 源 | 参考 Commit | 许可证 | 本地 `code_txt` 快照及 SHA-256 |
|---|---|---|---|---|
| **LSK3DNet** | `https://github.com/TuSimple/LSK3DNet` | `fb525f6dbc4c7782eb6406275f2f7071794e2455` | Apache-2.0 | `E:\litianhong\code_txt\Virconv改造模块\编码器改造\lsk3dnet-8a5edab282632443.txt`<br>`DB1978CE70BFF26F567D30F9464F1DEF8D73F1A150B39B3F732283D16443F4A4` |
| **LitePT** | `https://github.com/prs-eth/LitePT` | `436d04801c8151faebe66a1b2d368a9711e7e6aa` | MIT | `E:\litianhong\code_txt\Virconv改造模块\编码器改造\litept-8a5edab282632443.txt`<br>`61A83F3D94FFC563A61DC7C8B633B79AD4C9909127B32C182D7406D74CA66D90` |

---

## 2. 源码级符号映射表

| 供体文件与类 / 函数 | 本仓库目标文件与类 / 函数 | 移植策略 |
|---|---|---|
| `LSK3DNet/network/spvcnn.py::SparseBasicBlock` | `pcdet/models/backbones_3d/enc_graft/lsk3d_blocks.py::LSK3DSparseBasicBlock` | 原样保留 `1^3 SubMConv3d + BN` 残差旁路与两层 `K^3 SubMConv3d + BN + LeakyReLU` 主干；分离 `1^3` 与 `K^3` 的 `indice_key` 并显式补齐 `padding = k // 2` 以适配 `spconv 2.x` |
| `LitePT/litept/serialization/z_order.py::{KeyLUT, xyz2key, key2xyz}` | `pcdet/models/backbones_3d/enc_graft/litept_blocks.py::{KeyLUT, xyz2key, key2xyz}` | 原样复用（`depth <= 16` 查表 3D Morton 编码及 `(b << depth*3) \| code` 批隔离位拼接） |
| `LitePT/litept/serialization/hilbert.py::{encode, decode}` | `pcdet/models/backbones_3d/enc_graft/litept_blocks.py::{hilbert_encode, hilbert_decode}` | 原样复用 3D Hilbert 空间填充曲线编码与解码 |
| `LitePT/litept/serialization/default.py::{encode, decode}` | `pcdet/models/backbones_3d/enc_graft/litept_blocks.py::{encode, decode}` | 原样复用 `'z'`, `'z-trans'`, `'hilbert'`, `'hilbert-trans'` 序列化入口 |
| `LitePT/libs/pointrope/{pointrope_cuda.py, pointrope_torch.py}::PointROPE` | `pcdet/models/backbones_3d/enc_graft/litept_blocks.py::PointROPE` | 同时保留官方 CUDA 扩展调用接口与作者官方 `pointrope_torch.py` 纯 PyTorch 实现（自动探测 `pointrope` CUDA 扩展，未编译时自动回退官方 PyTorch 版，3 轴 `(x, y, z)` 频率表完全一致） |
| `LitePT/litept/model.py::{offset2batch, offset2bincount, batch2offset, Point, PointModule, PointSequential}` | `pcdet/models/backbones_3d/enc_graft/litept_blocks.py` 同名符号 | 原样复用 `Point.serialization` 与 `Point.get_padding_and_inverse(patch_size)` 的样本内循环借位补齐（`< patch_size` 短样本不补齐、绝不跨 `batch_idx` 借点） |
| `LitePT/litept/model.py::{PointROPEAttention, MLP, Block}` | `pcdet/models/backbones_3d/enc_graft/litept_blocks.py::{PointROPEAttention, MLP, Block}` | 原样保留 `head_dim % 6 == 0`、`QKV Linear -> PointROPE -> 变长分组注意力 -> Proj + DropPath + Pre-LN MLP` 结构；新增无 `flash_attn` 时的精确分段 `segmented_sdpa_varlen` 回退 |
| 新增舞台桥接器（适配 VirConv 64 维稀疏张量） | `pcdet/models/backbones_3d/enc_graft/litept_blocks.py::LitePTStageAdapter` | 阶段共享 `Linear(64 -> 96)` -> `LitePT Block x N`（`channels=96, num_heads=4, head_dim=24, mlp_ratio=2.0, enable_conv=False, enable_attn=True`）-> `Linear(96 -> 64)`（零初始化输出层或标准初始化配合外残差 `replace_feature`），严格保持 `SparseConvTensor.indices`、行顺序、`spatial_shape` 与 `indice_dict` 不变 |
| `pcdet/models/backbones_3d/spconv_backbone.py::VirConv8x` | `pcdet/models/backbones_3d/enc_graft/virconv_enc_backbones.py::{VirConv8xEncBase, VirConv8xEncE3}` | 保留 `MM` 双流 `NRConvBlock`（`vir_conv1..4`）、各阶段下采样 `SparseConv3d`、`conv_out`（`Z: 11 -> 4`, `64*4 = 256` BEV 通道）与多尺度字典 `x_conv1..4` 接口；统一训练与推理阶段按单 `X_TRANS` 视角独立编码 |

---

## 3. 保留、修改与删除机制清单

### 3.1 原样保留机制
1. **LSK3DNet 空间大核残差结构**：`1x1x1` 快捷分支（`SubMConv3d + BatchNorm1d`，即使 `in_channels == out_channels` 亦保留可学习重标定）与两层连续 `KxKxK SubMConv3d + BatchNorm1d + LeakyReLU` 主干相加。
2. **LitePT 3D 序列化分组注意力与 3D PointROPE**：
   - S3 采用 `patch_size = 64`、顺序 `('z',)`、`1` 个 `Block`；
   - S4 采用 `patch_size = 128`、顺序 `('z', 'z-trans')` 交替、`2` 个 `Block`；
   - `channels = 96, num_heads = 4 -> head_dim = 24`（满足 `24 % 6 == 0`，X/Y/Z 每轴分配 8 维 = 4 组二维旋转平面），`rope_freq = 100.0`。
3. **VirConv-T 多模态伪点分支与检测头损失**：
   - `conv1_mm..conv4_mm`（`NRConvBlock` 3D+2D 深度噪声抑制卷积）、`HeightCompression`（`256` 维 BEV 特征）、`BaseBEVBackbone`、`AnchorHeadSingle`、`TEDMHead` 及总检测损失 $L_0 = L_{\text{RPN}} + L_{\text{RCNN}}$ 均保持不变。

### 3.2 适应性修改（含实测验证数据）
1. **`spconv 2.x` `indice_key` 冲突隔离**：
   - 原始 `LSK3DNet` 在 `spconv 1.x/torchsparse` 风格代码中将同一个 `indice_key` 同时传入 `1x1x1` `layers_in` 与 `KxKxK` `layers`；在 `spconv 2.x` 中不同卷积核尺寸复用同一 `indice_key` 会复用错误的邻域哈希对或报错。`LSK3DSparseBasicBlock` 显式拆分为 `{indice_key}_1x1` 与 `{indice_key}_k{KxKxK}`，并显式传入 `padding = k // 2`。
2. **体素坐标轴双射映射**：
   - `spconv` `indices` 布局为 `[batch_idx, z, y, x]`，进入 `LitePTStageAdapter` 时映射为 `grid_coord = indices[:, [3, 2, 1]]`（即 `[x, y, z]` 非负整数网格坐标），输出仅通过 `replace_feature(orig_feat + delta_feat)` 替换特征矩阵，实测坐标双射一致且 `indice_dict` 100% 原样保留。
3. **注意力算子回退与 PyTorch 2.0.1 兼容**：
   - 训练服务器环境（`spconv2`：`PyTorch 2.0.1+cu118`）默认未安装 `flash_attn`、`timm`、`addict`，且 PyTorch 2.0.1 的 C++ 内置函数 `F.scaled_dot_product_attention` 不支持 PyTorch 2.1 新增的 `scale=` 关键字参数，亦不能对其调用 `inspect.signature`。
   - `litept_blocks.py` 采用 1 元素张量探测 `_SDPA_SUPPORTS_SCALE`，在无 `flash_attn` 时使用严格按 `cu_seqlens` 分段的 `segmented_sdpa_varlen`（同长度 `K` patch 批量并行计算，尾部 `< K` 样本独立计算，绝不跨样本泄漏）。
   - 实测与逐 patch 精确注意力对比：`fp32` 前向最大绝对误差 `1.91e-6`，`fp32` 反向梯度最大绝对误差 `1.91e-6`，跨样本泄漏最大绝对误差 `0.0`。
4. **分组学习率、权重衰减与 `60+5` 训练日程**：
   - 遵循 `LitePT` 官方 NuScenes/Waymo 配置（`OneCycleLR(max_lr=[0.002, 0.0002])` 的 `10:1` 卷积/注意力学习率比）：
     - `base_conv_and_heads`（VirConv 原层 + LSK3DNet 大核卷积，共 `281` 个参数张量）：`1.0x LR`（主阶段峰值 `0.01`），`weight_decay = 0.01`；
     - `attn_decay`（LitePT 线性变换与 MLP 矩阵权重，共 `16` 个参数张量）：`0.1x LR`（主阶段峰值 `0.001`），`weight_decay = 0.01`；
     - `attn_no_decay`（LitePT `LayerNorm` 权重/偏置及 1D 偏置，共 `34` 个参数张量）：`0.1x LR`（主阶段峰值 `0.001`），`weight_decay = 0.0`。
   - **后 5 轮退火微调（Epochs 61–65）**：继承第 60 轮模型权重与 Adam 一阶/二阶动量（`exp_avg`, `exp_avg_sq`），关闭 `gt_sampling` 与 `da_sampling`，采用独立余弦退火将主干学习率从 `0.0002` 降至 `0.000002`（注意力组系数 `0.5`）。
5. **推理多视角特征隔离与评估零抖动修复**：
   - 原始 `VirConv8x` 在 `eval()` 阶段将不同 `X_TRANS` 视角的体素沿 X 轴平移 `i * sparse_shape[2]` 拼接进单张稀疏网格，再以严格不等号 `begin_shape_ids < coords[:, 3]` 切分，存在两处隐患：（1）`x == 0` 边界体素在逆拆分时丢失（实测单样本 S3 边界测试从 `7` 行掉到 `5` 行）；（2）大核卷积（`5^3`/`7^3`）与全局序列化注意力会跨视角边界串扰。
   - `VirConv8xEncBase` 与 `VirConv8xEncE3` 统一训练与推理为逐视角独立 `_forward_real_single_view`，实测 6 视角推理跨视角串扰最大绝对误差 `0.0`；且当 `USE_LSK=False, USE_LITEPT=False` 时与 `VirConv8xEncBase` 输出最大绝对误差为 `0.0`。
   - `pcdet/datasets/dataset.py` 增加可选开关 `DETERMINISTIC_EVAL_DISCARD`（默认关闭以兼容历史配置，`ENC_E3.yaml` / `ENC_BASE.yaml` 开启），在 `eval` 阶段使用基于 `(seed, frame_id, view_idx)` 的局部 `RandomState` 执行 `input_discard_rate=0.8` 抽样，实测连续两次 16 帧 6 视角验证评测 `Car 3D AP_R40` 差值为 `0.0`。
   - 修复调用 `build_network` 时 `TEDHead.__init__` 原地修改 `cfg.MODEL.ROI_GRID_POOL.POOL_LAYERS[*].MLPS` 导致二次构建模型或重存有效配置时的维度污染（统一传入 `copy.deepcopy(cfg_local.MODEL)`，并经第 10 步检查点保存与新建实例重载恢复至第 20 步实测通过）。

### 3.3 明确删除 / 不引入的供体机制
1. **不引入 `LSK3DNet` 的动态权重剪枝（Dynamic Sparse Pruning：SDS 空间组剪枝与 CWS 通道剪枝）**：
   - `LSK3DNet` 原始训练流程依赖两阶段（先稠密大核预训练，再按 ERK 稀疏度在每轮重算掩码微调）。本协议要求在 `KITTI-mini` 上单次从零随机初始化训练 `60+5` 轮，且需隔离纯粹的「3D 大感受野几何编码能力」变量，因此保留完整 `5^3`（S2）与 `7^3`（S3）子流形卷积核，不引入动态剪枝掩码。
2. **不引入 `LitePT` 的 `GridPooling` 下采样池化与分割解码器上采样分支**：
   - `VirConv-T` 的 `conv_out` 与 `TEDMHead` 依赖 `spconv` 固定步长网格与 `indice_dict` 索引映射，`ENC_E3` 保留原有 `SparseConv3d(stride=2)` 下采样，仅在 S3/S4 阶段内通过 `LitePTStageAdapter` 对活跃体素做序列化分组自注意力增强。

---

## 4. 本地验证与服务器正式训练边界说明

- **本地开发机实测范围（已完成）**：
  - 在本地 Windows 环境（`RTX 3050 8 GB`, `PyTorch 2.6.0+cu124`，真实 `E:\litianhong\kitti` + `E:\litianhong\kitti_mini_1200_seed1024`）下，通过显式参数 `--allow-local-fallback` 启用精确多偏移 PyTorch `autograd.Function` 稀疏卷积与向量化旋转多边形 IoU 回退，完整跑通：
    1. 4 项单元测试（`tests.test_enc_e3_unit`）；
    2. 全量 `1,200 / 3,769` 帧文件完整性、`train ∩ val = ∅` 及 `kitti_dbinfos_train_mm.pkl` 零泄漏审计（[data_audit_report.json](../../output/enc_mini_s666/data_audit/data_audit_report.json)）；
    3. 真实 `KITTI-mini` 数据上 20 个有效参数更新步（含第 1 步与第 20 步全部 13 个子系统非零有限梯度与参数增量校验、第 10 步检查点保存/新建网络重载续训校验、投影一致性与有效性掩码校验、16 帧双次零抖动多视角验证前向校验，详见 [short_test_report.json](../../output/enc_mini_s666/short_test_ENC_E3/short_test_report.json)）。
- **Linux GPU 训练服务器正式运行要求**：
  - 正式 `60+5` 训练**严禁**加 `--allow-local-fallback`；脚本在默认模式下会自动调用原生 `spconv-cu118==2.2.6`（`conda activate spconv2`）及已编译的 `pcdet` CUDA 算子（若原生扩展缺失会直接报错阻断，防止误用回退层进行正式训练）。
  - 短测生成的临时检查点已在短测结束时自动清理，`output/enc_mini_s666/` 下无任何残留 `.pth` 权重，正式训练严格从 `epoch 0, step 0` 全网络随机初始化开始。
