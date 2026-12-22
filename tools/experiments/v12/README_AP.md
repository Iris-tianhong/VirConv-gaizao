# KITTI-mini：密度采样与远处50%上限的AP实验

## 验证加速：缓存精确密度分数

### 训练前离线建立全部验证缓存

在下面的训练命令上增加 `--prepare-density-cache-only`，并将output-dir改为单独的新报告目录（例如 `/mnt1/litianhong/virconv_outputs/v12_cache_prepare`）。
程序只建立验证loader，不创建训练loader/模型/优化器，不执行网络推理或AP评估。
第一遍经过全部3769帧及实际TTA分支建立缓存；第二遍再次遍历，确认全部帧覆盖且misses=0。
第二遍仍包含数据读取、变换、体素化等CPU处理，目的是验证真实路径可命中，不是纯读缓存测速。
输出 `cache_preparation.json`，成功时status=complete，passes中verify.misses=0。seconds为密度阶段时间，wall_seconds为完整该遍耗时。
中断可在另一个新output-dir重新执行并复用原cache-dir，已有条目将直接命中。
正式训练去掉 `--prepare-density-cache-only`，使用新的训练输出目录，保持相同cache-dir、数据与采样配置。
可共享缓存切换学习率，因为学习率不改变验证几何。不能保证整个验证都很快：推理、体素化、数据读取和AP计算仍会执行。
需要服务器原训练依赖（PyTorch/spconv等），只是不会构建或运行神经网络；本机仅完成缓存逻辑测试，未跑服务器3769帧预计算。
新增模块为 `tools/experiments/v12/prepare_validation_cache.py`，须与train_kitti_mini2.py一起同步。

当前工作区入口已更名为 `tools.train_kitti_mini2`。下文旧命令中的 `tools.train_kitti_mini` 应替换成 `tools.train_kitti_mini2`。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.train_kitti_mini2 \
  --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
  --data-root /mnt1/litianhong/kitti \
  --subset-dir /mnt1/litianhong/kitti_mini_1200_seed1024 \
  --output-dir /mnt1/litianhong/virconv_outputs/mini1200_density_far50_cached_seed666 \
  --workers 4 --seed 666 \
  --virtual-sampling density_far50 --density-radius 0.6 \
  --lr-schedule original \
  --density-cache-dir /mnt1/litianhong/virconv_cache/v12_density
```

同步 `tools/train_kitti_mini2.py`、`pcdet/datasets/dataset.py`，以及v12中的 `detector_sampling.py`、新增 `density_cache.py`；已有 `virtual_point_filter.py` 和 `lr_schedule.py` 仍需保留。

首次验证自动按实际TTA分支的输入创建缓存，仍需计算密度；以后轮次、其他使用相同几何配置的实验可以复用该目录。
缓存键包含裁剪后全部候选XYZ及顺序/类型、实际需要排序点的掩码、半径、SciPy版本及算法版本。
数据、变换、裁剪或预算造成输入/查询点变化会使用新的键。缓存只保存分数，不保存选择结果，原seed消耗和同分随机排序不变。
文件原子写入，读取时检查形状、类型、非负值和SHA256；损坏会报出具体路径，不默默使用。

另外，仅查询 `0 < quota < 桶点数` 的点；支持树仍含所有候选点，避免漏掉跨桶邻居。近邻结果与完整球形统计保持一致。
训练只启用跳过无用查询，不使用磁盘缓存；增强后几何通常变化，避免生成大量无复用价值的文件。
验证workers保持0，随机规则保持原样。

`train.log` 和每轮 `epochs.jsonl` 的 `density_cache` 保存 hits、misses、实际查询点数和密度阶段seconds。
首次通常多为miss，后续相同输入应主要为hit；GPU推理、体素化、读原始数据和AP计算仍会耗时。
不指定 `--density-cache-dir` 可关闭缓存。缓存可跨实验共享，正式输出目录仍须是新的。
未压缩int64分数大约每8万点0.64MB；3769帧×3分支约数GB，需预留磁盘空间；不要写入原始KITTI数据目录。
当前无断点续训功能。同步代码不会更新已经启动的Python进程；本次没有终止或重启用户训练。

本机000006原始坐标测试（83061虚拟点）：原完整查询加选择约1.063秒，首次建缓存1.096秒，5次缓存命中中位数0.01366秒，保留点逐点一致。
这仅代表该CPU筛选阶段，不能换算为整个验证的加速倍数。结果在 `output/v12/cache_speed_check/result.json`。
测试：`python -m unittest tools.experiments.v12.test_density_cache tools.experiments.v12.test_detector_sampling tools.experiments.v12.test_virtual_point_filter -v`。

## 学习率曲线独立切换

`--lr-schedule original`（默认）沿用VirConv-T YAML和原OneCycle调度器。
当前配置LR=0.01、DIV_FACTOR=10、PCT_START=0.4、60轮：初始0.001，约24轮后达到0.01，随后余弦降至接近1e-7。
前40%步骤也是余弦上升。该分支不采用DECAY_STEP_LIST的35/45轮阶梯下降；LR_WARMUP=False只关闭额外预热，不取消OneCycle升温阶段。
Mini与全量每轮步数不同，所以总更新次数不同；按训练进度的LR形状相同。

`--lr-schedule v10_cosine`采用v10/train_s0_screening_bs4.py的曲线形状，峰值和最低目标值调整为当前VirConv-T原配置：

| 设置 | 值 |
|---|---:|
| START_LR | 0.0003 |
| PEAK_LR | 0.01 |
| MIN_LR | 0.0000001 |
| WARMUP_EPOCHS | 3 |

设每轮S步，总轮数E，t为从0开始的优化器步，W=3S，T=ES：

```text
t < W:  lr = start + (peak-start) * t/(W-1)
t >= W: lr = min + (peak-min)/2 * (1 + cos(pi*(t-W)/(T-W-1)))
```

前3轮线性预热，之后余弦下降；最后一个优化器步精确达到MIN_LR。总轮数读取YAML，必须有足够的预热与下降步骤；E=60时沿用v10的3轮预热加57轮余弦下降形状，但上下限已按用户要求对齐VirConv-T。
峰值出现在预热末步与下降首步。调度按每个batch更新、在optimizer.step之前设置，并非每轮只改一次。

注意：以上PEAK_LR/MIN_LR是lr_schedule.py中的显式常量，不会自动跟随以后修改的YAML；原OneCycle最低目标值为 LR / DIV_FACTOR / 10000，当前为1e-7，不是初始值0.001。

本开关**只切换LR曲线**：优化器仍是原Adam OptimWrapper，MOMS=[0.95,0.85]及PCT_START控制的动量曲线保留，batch size/weight decay/轮数/seed都沿用当前配置。
v10完整脚本还使用AdamW、固定betas=(0.9,0.99)、batch size=4、seed1024等；本开关不表示复现v10整套训练。
两种新密度AP实验比较学习率时，应使用相同batch size、seed、采样方法与验证协议。

直接在后面的密度训练命令末尾加：

```text
--lr-schedule original
```

或：

```text
--lr-schedule v10_cosine
```

并分别使用新输出目录，例如 `mini1200_density_far50_lr_original_seed666` 和 `mini1200_density_far50_lr_v10cosine_seed666`。
无需编辑共享YAML。要调整新曲线的数值，可修改 `tools/experiments/v12/lr_schedule.py` 的 `schedule_settings('v10_cosine')`，当前常量即上表。
original分支的LR参数继续在YAML的OPTIMIZATION中调整。

`effective_config.yaml` 的 `OPTIMIZATION.MINI_LR_SCHEDULE` 保存选项和新曲线数值；选择v10_cosine时，这些数值决定实际LR，原 `OPTIMIZATION.LR` 保留原配置供native调度器初始化。
`protocol.json`与best.pth记录LR方案、每轮步数；`metrics.csv`和`epochs.jsonl`新增`lr_last_step`记录每轮最后一次更新实际使用的LR。
TensorBoard的`meta_data/learning_rate`记录每一步实际LR。选择开关用于新实验；当前mini入口没有断点续训，不能中途换曲线继续已有运行。
该CLI开关只由train_kitti_mini读取，其他训练入口不会自动应用MINI_LR_SCHEDULE。

CPU验证：`python -m unittest tools.experiments.v12.test_lr_schedule -v`，用更新后的上下限逐步比较v10公式，并验证原调度器动量不变、首末值和步数边界。

## 实验定义

入口仍为 `python -m tools.train_kitti_mini`，增加 `--virtual-sampling`：

| 参数 | 行为 |
|---|---|
| original（默认） | 保留原始输入随机删点实现：训练2桶、验证10桶 |
| random_far50 | 训练和验证均10个x桶，x>=48米桶最多保留50%，桶内随机 |
| density_far50 | 与random_far50相同预算，桶内按半径0.6米虚拟邻居数降序保留 |

**50%是远处桶的保留上限，不是全场景统一保留50%。**
近处使用原预算公式，纯密度对所有桶排序；远处 `K'=min(K,floor(0.5*N))`，不回填。
`--density-radius` 默认0.6。GT、图像标签、真实点不参与密度打分；真实点流保持原处理流程。

接入位置为 DatasetTemplate.input_point_discard 的显式配置分支。
新策略先将虚拟点裁剪至POINT_CLOUD_RANGE，再统计删点前邻居、计算预算、选择点，保留所有特征列和候选原行序。
原方法的随机顺序及范围处理未改。random_far50与density_far50在候选范围、预算、顺序规则和随机种子消耗上相同。

**坐标约定：这里的x是调用删点函数时的坐标。**
训练时已完成数据库增强、旋转/缩放和场景交换；验证时已完成各TTA分支变换。
因此x>=48不是增强前的物理距离；半径也是当前坐标单位。
这能覆盖数据库增加的虚拟点，但不与原始坐标下的离线掩码逐点等同。
验证每个TTA分支独立筛选。此选择写入protocol.json及best.pth的virtual_sampling字段。

## 同步到服务器

保持相同仓库相对路径，至少同步：

- `pcdet/datasets/dataset.py`
- `tools/train_kitti_mini.py`
- `tools/experiments/v12/detector_sampling.py`
- `tools/experiments/v12/virtual_point_filter.py`

建议同步整个v12文件夹以包含测试与文档。无需改共享VirConv-T.yaml。
新增代码依赖NumPy、SciPy，原训练仍依赖现有PyTorch/CUDA/spconv环境。

## 正式训练与每轮AP评估

在服务器项目根目录运行密度实验：

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.train_kitti_mini \
  --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
  --data-root /mnt1/litianhong/kitti \
  --subset-dir /mnt1/litianhong/kitti_mini_1200_seed1024 \
  --output-dir /mnt1/litianhong/virconv_outputs/mini1200_v12_density_far50_seed666 \
  --workers 4 --seed 666 \
  --virtual-sampling density_far50 --density-radius 0.6
```

同预算随机对照：

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.train_kitti_mini \
  --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
  --data-root /mnt1/litianhong/kitti \
  --subset-dir /mnt1/litianhong/kitti_mini_1200_seed1024 \
  --output-dir /mnt1/litianhong/virconv_outputs/mini1200_v12_random_far50_seed666 \
  --workers 4 --seed 666 \
  --virtual-sampling random_far50
```

原流程基线：

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.train_kitti_mini \
  --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
  --data-root /mnt1/litianhong/kitti \
  --subset-dir /mnt1/litianhong/kitti_mini_1200_seed1024 \
  --output-dir /mnt1/litianhong/virconv_outputs/mini1200_original_seed666 \
  --workers 4 --seed 666 \
  --virtual-sampling original
```

三组串行使用同一GPU，保持同一YAML、训练子集、验证集和seed。输出目录必须是新的。
当前本地YAML为batch_size=2、60轮、LR=0.01；以服务器实际YAML和输出effective_config.yaml为准。
1200帧训练、3769帧验证、增强数据库限制由原mini入口继续检查。

## 结果与比较口径

- 每轮执行完整验证，`metrics.csv`、`epochs.jsonl`保存全部返回的AP指标和训练/验证耗时。
- 默认以 `Car_3d/moderate_R40` 选择最佳，只保留 `best.pth`；`best.json`记录最佳轮数和分数。
- `effective_config.yaml`记录实际采样配置及优化器配置，`protocol.json`记录实验语义。
- density_far50对比random_far50，检验同预算下的密度选择收益。
- density_far50对比original，检验完整采样改动的收益；这同时涉及训练桶数、范围裁剪、远处预算、点顺序等变化，不能全部归因于密度。
- 建议同时比较最佳轮指标与相同轮数的AP曲线，关注Easy/Moderate/Hard R40，不只看单个最好数值。
- 本实验是mini训练集上的KITTI验证AP，并非KITTI官方测试榜结果。默认评估不是按48米分段AP。

正式训练和验证均使用该策略。以后单独用其他入口加载best.pth时，必须加载对应effective_config.yaml（其中包含V12_VIRTUAL_SAMPLING），或显式设置同样配置；权重中的元数据不会自动替换数据集配置。

## 验证范围与性能

```text
python -m unittest tools.experiments.v12.test_detector_sampling tools.experiments.v12.test_virtual_point_filter tools.test_train_kitti_mini -v
```

CPU测试覆盖实际dataset方法分派、训练/验证相同新策略、远处配额、离线公式一致性、完整特征列和输入保护、范围裁剪、空点集、随机流一致性、mini索引隔离、指标选择及best原子替换。
本机未运行CUDA训练、spconv端到端或真实AP；需在服务器执行以上命令。
密度查询在CPU数据加载阶段执行，每次增强/TTA后重新计算；未缓存、未GPU加速。
mini入口的验证workers仍为0，密度计算可能明显增加每轮验证时间；关注epochs.jsonl的eval_seconds，不要把邻域耗时当成GPU推理延迟。

## 训练时间与验证时间问题

**当前训练阶段不读取、也不保存密度缓存，每次都重新计算密度并选点。缓存只用于验证阶段，而且缓存的是密度分数，不是“被删除的点”。**

我核对了本地当前代码。下面的说明以服务器运行的代码与本地一致、启动参数为 `--virtual-sampling density_far50` 为前提。

**1．训练为什么没有明显变慢？**

最主要的解释是：**单帧密度计算时间，不等于训练每个 batch 新增的等待时间。**

当前入口中：

- 训练：`workers=args.workers`，默认是 **4 个数据加载进程**。
- 验证：`workers=0`，在主进程加载、计算密度。
- 训练每帧只有一次视角处理；当前配置验证使用 **3 个变换视角**。

代码见 [train_kitti_mini2.py (line 172)](/E:/litianhong/VirConv/tools/train_kitti_mini2.py:172)。

训练过程中，CPU worker 在准备后面的数据时，GPU 可以同时进行当前 batch 的前向和反向计算。稳定运行后，可粗略理解为：

\[ T_{\text{每批训练}} \approx \max\left(T_{\text{数据准备吞吐}},T_{\text{GPU训练}}\right) \]

而不是简单相加：

\[ T_{\text{每批训练}} = T_{\text{密度计算}}+T_{\text{GPU训练}} \]

例如，假设每帧密度计算需要 2 秒，4 个 worker 理想情况下约能提供每秒 2 帧。如果 GPU 消费数据的速度没有超过这个速度，密度计算就可以大部分被并行加载掩盖。实际还受 CPU 核数、内存带宽和其他预处理影响。

另外还有两个可能因素：

- **密度保留的点更集中，可能产生更少的非空体素**，从而减少稀疏网络计算量，抵消部分预处理开销。但这一点需要记录实际体素数才能确认。
- 单帧测试与服务器训练的 CPU、SciPy 版本、点数、数据增强后点分布可能不同，之前约 2 秒不能直接作为训练环境中的固定耗时。

因此，你观察到的现象是合理的，但**不能据此认为密度检索本身已经很快**。要确定各因素的贡献，需要分别统计数据等待、密度计算和 GPU 时间；目前仅凭训练总时长还无法量化。

**2．缓存版与原先单帧测试，核心算法变了吗？**

**球形邻域计数和按密度排序的核心没有改变，仍然是精确计算，不是体素近似。**

| 项目     | 原先单帧计算                 | 当前训练/缓存版                  |
| -------- | ---------------------------- | -------------------------------- |
| 邻域     | 半径 \(r\) 的球形邻域        | 相同                             |
| 检索     | SciPy `cKDTree`              | 调用同一个底层函数               |
| 分数     | 邻域内其他虚拟点数量         | 相同                             |
| 选择     | 每个距离分箱内按分数选 Top-K | 相同                             |
| 同分处理 | 随机打乱后稳定排序           | 相同                             |
| 查询范围 | 通常查询所有候选点           | 跳过全保留、全删除分箱中的查询点 |
| 缓存     | 无                           | 验证时可以保存、读取分数         |

这里最重要的是：**跳过某些查询点，不代表从邻域支持集合中删除这些点。**构建 KD-tree 时仍使用全部候选虚拟点，因此分箱交界处的邻居计数不会因此改变。

训练使用增强后的点云，验证使用相应变换后的点云；这与最初单帧原始点云不同。还有远处 50% 上限等实验规则差异，所以不能说所有历史实验最终保留的点都相同。准确说法是：

> 对相同输入、参数、分箱配额和随机种子，缓存优化前后的密度选择规则一致。

训练缓存开关在 [dataset.py (line 194)](/E:/litianhong/VirConv/pcdet/datasets/dataset.py:194)：

```
cache_dir=None if self.training else self.dataset_cfg.get(
    'V12_DENSITY_CACHE_DIR', None
)
```

因此，即使启动时传了缓存目录，**训练仍重新计算**。这样可以让密度对应当前经过增强、裁剪等处理后的实际点云。

**3．现在密度删点的代码在哪里？**

| 作用                                                 | 代码位置                                                     |
| ---------------------------------------------------- | ------------------------------------------------------------ |
| 数据集调用入口；决定训练不缓存、验证可缓存           | [dataset.py (line 194)](/E:/litianhong/VirConv/pcdet/datasets/dataset.py:194) |
| 当前正式实验：范围裁剪、10 分箱、远处 50% 上限、选点 | [detector_sampling.py (line 11)](/E:/litianhong/VirConv/tools/experiments/v12/detector_sampling.py:11) |
| 读取/计算/保存密度分数                               | [density_cache.py (line 21)](/E:/litianhong/VirConv/tools/experiments/v12/density_cache.py:21) |
| 球形邻域精确计数、原始配额、Top-K                    | [virtual_point_filter.py (line 16)](/E:/litianhong/VirConv/tools/experiments/v12/virtual_point_filter.py:16) |
| 最初三种方法独立计时                                 | [benchmark_sampling.py (line 7)](/E:/litianhong/VirConv/tools/experiments/v12/benchmark_sampling.py:7) |

当前实际调用关系是：

```
DatasetTemplate.input_point_discard
  → sample_for_detector
    → density_scores
      → neighbor_counts（缓存未命中时）
    → select_points
```

**4．当前实际使用的公式和规则**

设 \(V=\{\mathbf p_1,\ldots,\mathbf p_N\}\) 为**经过当前数据处理、并裁剪到检测范围内的虚拟点集合**。以下坐标是当前点云坐标，训练时可能已经增强。

① 每个点的密度分数

\[ s_i= \sum_{\substack{j=1\\j\ne i}}^N \mathbf 1\left(\|\mathbf p_j-\mathbf p_i\|_2\le r\right), \qquad r=0.6\ \text{m} \]

即以该点为球心，统计半径 0.6 米以内的其他虚拟点，排除自身。

如果按你最初提出的单位体积密度写：

\[ \rho_i=\frac{s_i}{\frac43\pi r^3} \]

因为所有点的 \(r\) 相同，分母是常数：

\[ \operatorname{TopK}(\rho_i)=\operatorname{TopK}(s_i) \]

所以代码直接使用计数 \(s_i\)，没有实际除以球体积。

**当前正式训练使用纯虚拟点密度，没有加入真实 LiDAR 点权重。**之前可视化中的加权方法才是：

\[ s_i^{\text{weighted}}=N_V(i)+3N_L(i) \]

② 按 \(x\) 坐标分成 10 箱

\[ b_i=\min\left(\left\lfloor\frac{x_i}{6}\right\rfloor,9\right) \]

对应：

```
[0,6), [6,12), …, [48,54), [54,+∞)
```

最后一箱实际上仍受检测范围上限限制。这里的 \(x\) 是前向坐标，**不是欧氏距离**。

③ 先求原始规则的保留配额，再限制远处

令第 \(b\) 箱点数为 \(n_b\)，原始预算函数得到的保留数为 \(q_b^{\text{orig}}\)。当前代码保留该函数的距离预算和整数取整逻辑，再执行：

\[ q_b= \begin{cases} q_b^{\text{orig}},&b<8\\[2mm] \min\left(q_b^{\text{orig}},\lfloor0.5n_b\rfloor\right),&b\ge8 \end{cases} \]

因此，**当前 `density_far50` 并不是全场景统一保留 50%**：

- \(x<48\) 米：沿用原始预算。
- \(x\ge48\) 米：每箱最多保留 50%。
- 远处少保留的点数不补给近处。
- 原始预算仍由 `INPUT_DISCARD_RATE` 控制；当前本地 YAML 为 `0.8`。
- 新方法训练和验证统一使用 10 箱，而原始路径训练默认使用 2 箱。这是之前实验方案的差异，不是缓存带来的变化。

④ 每箱独立保留最高分的点

\[ K_b=\operatorname{TopK}_{i:b_i=b}(s_i,q_b), \qquad V_{\text{keep}}=\bigcup_{b=0}^{9}K_b \]

同分点通过随机打乱后的稳定排序决定先后。真实 LiDAR 点不参与这次密度删点。

缓存只替代上述第①步中的重复计算；**裁剪、分箱、配额和 Top-K 仍然照常执行**。


## 断点续训（2026-11-03）

入口支持 --resume /path/best.pth 或 last.pth，必须指定新的 --output-dir。检查点同目录必须有 protocol.json 与 effective_config.yaml。自动读取原模型配置、总轮数、batch size、优化参数、采样策略、密度半径、seed及保存的学习率设置；恢复时命令行这些设置不覆盖原实验。数据路径由命令行给出，必须指向同一数据集。缓存路径可覆盖。

恢复模型和优化器，验证 it==epoch*steps_per_epoch，从epoch+1训练到原总轮数，学习率/动量按累计迭代恢复。保留历史best到新目录。新日志只记录续训轮次；旧日志保留在原目录。每轮训练和验证结束后原子覆盖last.pth，best.pth仅精度提高时更新。中途崩溃恢复最近已保存轮次，不恢复未保存的半轮。

新检查点保存Python/NumPy/Torch CPU/CUDA随机状态；旧检查点缺少时给出警告，不能保证不中断轨迹复现。CUDA非确定性仍可能造成差异。本地无Torch/CUDA环境，仅完成参数/状态校验和学习率相关CPU测试，需服务器运行验证。
