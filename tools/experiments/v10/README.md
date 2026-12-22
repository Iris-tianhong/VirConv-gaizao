# V10 / G1A：虚拟点深度误差排序

## 审查结论

总路线 `G1A → G1B → S0 → G2 → S1` 可以执行。本目录只实现第一轮 G1A，
冻结 PENet，不运行或训练 detector，不实现 Gaussian、ray spreading 或 free-space。
当前方案不是完全没有问题；以下修正已反映在实现和报告中。

1. **PENet confidence 的语义不成立。** 当前 `PENet_C2` 没有输出最终深度可靠度。
   ENet 的两个 confidence 是 RGB/depth **融合权重**，CSPN kernel confidence 是核选择权重，
   都不能直接解释成“误差越小 confidence 越高”。因此保留两个融合权重，
   第一轮比较 `distance / fusion_entropy / branch_disagreement / nearest_lidar_pixel_dist`。
   熵定义为 `-sum(w*log(w))`，仅表示融合歧义的启发式分数。
   深度分支本身还输入 RGB 分支预测，所以 disagreement 也不是独立 ensemble 方差。

2. **KITTI detection 没有自动对应的独立深度 GT。** 不允许把模型输入的 LiDAR
   再作为误差 GT。正式模式要求 detection 六位帧号到 depth GT 的显式映射，
   并排除 PENet 输入已有 sparse observation 的像素。半稠密 accumulated GT
   仍需说明时序误差、动态目标偏差和与输入/训练数据的关系。
   `--gt-provenance` 是人工来源声明，代码无法证明这个声明真实。
   没有这类 GT 时可以运行留出诊断，但它改变了输入与 VP 分布，不能替代正式实验。

3. **本项目 VP 没有语义前景过滤。** 原始流程是全图反投影、LiDAR-z < 1、
   angular sampling；随后 `beta=1` 虚拟点进入 x-bin 随机丢弃。
   正式模式读取原始 `velodyne_depth/<frame>.npy`，保留 float16 保存后的实际几何，
   通过校准反投影找回原像素，并与本次预测检查对齐。
   Detector VP 使用原始 `partition/input_point_discard` 方法、固定每帧 seed，
   再限制到 voxel bounds。只分析未旋转的 canonical view，未重放旧进程或其他 TTA 的 RNG。
   原方法按 LiDAR **x** 分箱丢弃，不能擅自替换成欧氏距离分箱。

4. **前景与目标框区域不同。** 没有外部语义掩码时不输出 foreground/background 指标，
   不能将 KITTI bbox 内的背景当成语义 foreground。目标分析明确命名为 GT 2D box ROI。
   3D box 本身也不能给每个像素提供表面 depth GT。

5. **AUSE 必须明确数值口径。** 101 个删除比例覆盖 [0,1]，r=1 使用最低分组的极限
   MAE，不计算空集合 MAE。分数并列时使用分组内期望保留，避免顺序产生虚假排序能力。
   同时输出米单位 raw AUSE 和除以该集合初始 MAE 的 normalized AUSE。
   Random 的期望 MAE 精确等于原始 MAE，使用解析期望替代 100 次 Monte Carlo。

6. **G1A 只是项目筛选。** 每次 bootstrap 有放回抽 frame，将所有抽中点合并后重新算
   AUSE；不是 bootstrap 像素，也不是平均 per-frame AUSE。多个候选选最佳会产生
   选择偏差，因此同时给普通 95% CI 与三项比较 Bonferroni familywise CI。
   相邻帧仍可能相关，可按 manifest 的 sequence 聚类 bootstrap。
   20m 分箱仍有剩余 distance confounding，箱内保留 distance baseline。
   四个现成信号失败只能说明**当前信号**不支持继续投入，不能证明所有 learned uncertainty
   都不可能有效。PENet 训练集重叠需另行审计，不能仅凭 val.txt 保证 held-out。

后续总方案仍应坚持 G1B 校准、hard/soft voxel 分开、fixed/distance/shuffle sigma、
同预算消融、距离分层预算、单向 free-space 检查，以及预算裁剪前后质量守恒口径。
这些第一步不会提前实现。

相关工作核查只验证了关键先例，不是截至 2026-10 的穷尽 novelty 检索。
[GaussianLSS (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/html/Lu_Toward_Real-world_BEV_Perception_Depth_Uncertainty_Estimation_via_Gaussian_Splatting_CVPR_2025_paper.html)
已经研究深度不确定性和 Gaussian BEV，因此不宜声称首次传播深度 uncertainty。
[KITTI depth devkit](https://github.com/joseph-zhong/KITTI-devkit)
明确说明 accumulated GT、11 帧累积和 PNG /256 的数据格式；其 raw sequence 帧号
不能直接当成 detection 六位编号。

## 文件

- `export_g1a.py`：一次 frozen PENet 推理，用 forward hooks 导出两个分支与融合权重；
  independent/held-out 两种数据导出。
- `metrics.py`：tie-aware sparsification、raw/normalized AUSE、Spearman、AUROC、AP/AUPRC、
  tail prevalence、Top10% risk lift、paired cluster bootstrap。
- `analyze_g1a.py`：整体/目标/距离分层、逐帧结果、bootstrap、JSON/Markdown/PNG 报告。
- `test_g1a.py`：统计不变量、输入 GT 排除、原始 sampler 对齐、CPU 端到端报告测试。
- `build_gt_manifest.py`：使用官方 object devkit 的映射生成 GT manifest 与对应可用帧列表。
- `test_gt_manifest.py`：检查官方映射置换方向、缺失 GT、重复 GT、尺寸与输出配套关系。

所有命令从 **VirConv 仓库根目录** 运行；请将下方仓库/数据路径替换成服务器实际值。
与已有实验一致，目录位于 `tools/experiments/v10`。

## 环境与快速检查

使用原来能运行 PENet 的 Python/CUDA/spconv 环境；离线部分只依赖
`numpy scipy pillow matplotlib`，不要求 PyTorch、pcdet 或 CUDA。
不要为本实验升级原有 PyTorch/spconv。

仓库 checkpoint 可以包含 `PENet_C2_train` 的 `dimhalf_s2/att_12` 参数。
原项目使用 accelerated `PENet_C2` 推理时不使用这两个模块，导出器只允许其已知
12 个 Conv/BN state keys，并写入 `checkpoint_load.json`；未知额外参数或推理模型
必需状态缺失仍会报错。这不声称训练版与加速推理版 forward 数值完全等价。
导出代码更新后配置哈希会变化，请使用新的输出目录，避免与旧缓存混用。

```bash
cd /root/VirConv
python -m unittest tools.experiments.v10.test_g1a -v
python -m tools.experiments.v10.export_g1a --help
python -m tools.experiments.v10.analyze_g1a --help
```

## 正式实验：已有独立或经审计的半稠密 GT

### 从 annotated depth 压缩包生成 manifest

还需要官方 **object development kit** 内的 `train_mapping.txt` 和 `train_rand.txt`，
仅有 `data_depth_annotated.zip` 无法确定 detection 六位帧号对应哪张深度图。
从 [KITTI 3D detection 页面](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d)
下载 object development kit；按其中 [官方 readme 的映射说明（镜像）](https://raw.githubusercontent.com/bostondiditeam/kitti/master/resources/devkit_object/readme.txt)
使用 `mapping[train_rand[detection_id]-1]`。不能直接以 detection_id 查 mapping，
也不能对 train_rand 使用逆置换。

先解压到独立目录，替换以下两个 ZIP 的实际位置（`-n` 不覆盖已存在文件）：

```bash
mkdir -p /mnt1/litianhong/kitti_depth_annotated /mnt1/litianhong/kitti_object_devkit
unzip -n /实际路径/data_depth_annotated.zip -d /mnt1/litianhong/kitti_depth_annotated
unzip -n /实际路径/devkit_object.zip -d /mnt1/litianhong/kitti_object_devkit
```

将本次新增的脚本同步到服务器仓库，然后运行：

```bash
cd ~/VirConv
python -m tools.experiments.v10.build_gt_manifest \
  --depth-root /mnt1/litianhong/kitti_depth_annotated \
  --mapping-dir /mnt1/litianhong/kitti_object_devkit \
  --detpath /mnt1/litianhong/kitti/training \
  --frame-list /mnt1/litianhong/kitti/ImageSets/val.txt \
  --output-dir output/v10/g1a_gt_mapping
```

脚本递归匹配完整左相机 GT，搜索 annotated-depth 的 train **和** val：
depth 数据集的 train/val 与 detection 的 train/val 不是同一划分。
它不重命名、不移动、不重采样 GT，也不复制大量 PNG。
会检测重复候选、坏 PNG、非深度 PNG，并要求检测 RGB 与完整 GT 尺寸相同；
这是格式/尺寸检查，不能代替原始 RGB 像素身份或训练集独立性审计。

输出：

```text
output/v10/g1a_gt_mapping/
  g1a_gt_manifest.csv       # frame_id,gt_path,sequence,raw_frame
  g1a_frames_with_gt.txt    # 原请求顺序中成功匹配的 detection 帧号
  missing_gt.csv           # 找不到 GT 的帧与官方 raw 序列/帧号
  manifest_summary.json    # 匹配数、缺失数、序列、映射哈希与验证边界
```

重复运行不覆盖以上文件，请选择新的输出目录。
若匹配为零，先检查 ZIP 解压结构与映射文件，不能进入 depth 导出。
有部分缺失时明确只评估成功匹配的子集；不要沿用原始 val.txt，否则原导出器会因缺 GT 停止。
请先回读 `manifest_summary.json`，查看匹配数及序列列表。

下一步正式模式的 **三帧冒烟**命令为：

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.v10.export_g1a \
  --detpath /mnt1/litianhong/kitti/training \
  --frame-list output/v10/g1a_gt_mapping/g1a_frames_with_gt.txt \
  --checkpoint tools/PENet/pe.pth.tar \
  --mode independent \
  --gt-manifest output/v10/g1a_gt_mapping/g1a_gt_manifest.csv \
  --gt-provenance "KITTI官方11帧累积depth GT；按object devkit映射；图像与GT尺寸已检查；排除输入LiDAR像素；训练重叠与动态目标偏差仍待审计" \
  --max-frames 3 --seed 1024 \
  --output-dir output/v10/g1a_independent_smoke

python -m tools.experiments.v10.analyze_g1a \
  --input-dir output/v10/g1a_independent_smoke \
  --output-dir output/v10/g1a_independent_smoke/analysis \
  --bootstrap 20 --seed 1024
```

先准备一个 CSV。`frame_id` 必须六位并与 detection 图像逐帧对齐，`sequence` 可选，
按 sequence bootstrap 时必填。相对 `gt_path` 相对于 CSV 所在目录解析。
下列仅示意文件格式，不能凭示例编造帧号对应关系：

```csv
frame_id,gt_path,sequence
000001,/actual/path/to/aligned/depth_gt/000001.png,actual_raw_sequence_id
000002,/actual/path/to/aligned/depth_gt/000002.png,actual_raw_sequence_id
```

GT 支持 KITTI uint16 PNG（/256）或二维 float NPY（camera-z 米）。
必须为原始图像坐标系完整图或其 **左上** `[0:352,0:1216]` 裁剪。
不能直接使用坐标不一致的 `val_selection_cropped`，本仓库 PENet loader
实际使用左上裁剪，非 bottom/center crop。

**三帧冒烟**（仅检查导出、对齐、报告，不产生正式 GO/NO-GO）：

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.v10.export_g1a \
  --detpath /mnt1/litianhong/kitti/training \
  --frame-list /mnt1/litianhong/kitti/ImageSets/val.txt \
  --checkpoint tools/PENet/pe.pth.tar \
  --mode independent \
  --gt-manifest /actual/path/g1a_gt_manifest.csv \
  --gt-provenance "填写真实的GT来源、像素坐标与独立性审计说明" \
  --max-frames 3 --seed 1024 \
  --output-dir output/v10/g1a_independent_smoke

python -m tools.experiments.v10.analyze_g1a \
  --input-dir output/v10/g1a_independent_smoke \
  --output-dir output/v10/g1a_independent_smoke/analysis \
  --bootstrap 20 --seed 1024
```

**完整运行**：frame-list 中每个帧都必须有 GT 映射，缺失时会停止。
如果仅部分 val 帧有 GT，应先建立对应子集 frame-list，并在论文报告选择方式，
不要自动跳过后仍声称完整 val。对于已有 depth train overlap 的序列，
应先准备 disjoint held-out frame-list；不进行 signal 参数学习，所以此脚本不训练/划分新网络。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.v10.export_g1a \
  --detpath /mnt1/litianhong/kitti/training \
  --frame-list /mnt1/litianhong/kitti/ImageSets/val.txt \
  --checkpoint tools/PENet/pe.pth.tar \
  --mode independent \
  --gt-manifest /actual/path/g1a_gt_manifest.csv \
  --gt-provenance "填写真实的GT来源、像素坐标与独立性审计说明" \
  --seed 1024 --output-dir output/v10/g1a_independent

python -m tools.experiments.v10.analyze_g1a \
  --input-dir output/v10/g1a_independent \
  --output-dir output/v10/g1a_independent/analysis \
  --bootstrap 1000 --bootstrap-unit frame --seed 1024
```

manifest 含完整 sequence 时，将 `--bootstrap-unit frame` 改为 `sequence`。
若有真正的二值语义前景掩码，导出时添加 `--foreground-dir /actual/masks`，
文件为 `<frame_id>.npy`，与原图坐标一致、非零表示前景；不存在则明确缺项。
默认 `--mm-path velodyne_depth --discard-rate 0.8`，
point cloud range `[0,-40,-3,70.4,40,1]` 与当前 VirConv-T 配置一致；
如果服务器模型配置不同，需要显式传入对应值。

## 复用 G1A 缓存拟合局部深度残差

```powershell
python -m tools.experiments.v10.run_local_depth_residual --input-dir output/v10/g1a_independent_full --output-dir output/v10/local_depth_residual --frames 000001 000002 000004 000006
```

省略 `--frames` 会处理全部缓存帧。命令只读取现有 `independent` 导出，逐帧校验虚拟点文件和像素/深度对应。默认用预测深度图的 `7×7` 窗口拟合逆深度平面，排除中心像素，至少需要 12 个有效邻点。拟合不使用 GT。支撑不足或共线时保留该点，参考深度及残差记为 `NaN`。

- `virtual_points/<frame>.npz` 保存检测器虚拟点 ID、像素、预测与 GT 深度、平面参考深度、带符号的相机深度残差（预测减参考）、绝对逆深度残差及有效标记。
- `coverage.csv` 和 `summary.json` 分别保存逐帧计数和汇总。分母为对应分组的全部检测器虚拟点，分别统计深度标签覆盖、平面拟合覆盖及两者交集。
- `car_2d_roi` 沿用 G1A 的 Car 2D 框区域，可能包含背景。提供 `--car-mask-dir` 时，每帧需有同预测图尺寸且坐标对齐的 `<frame>.npy`，其中 `0` 为非 Car，正整数为 Car 实例 ID。此时邻域只取同 ID，额外统计掩码内射线以及拟合窗口是否跨出该实例。掩码确认像素归属，点的表面深度仍需独立参考验证。
- 已有 KITTI 累积深度标签继承 G1A 的输入 LiDAR 像素排除与动态物体限制。覆盖率只表示标签或参考平面可用的比例。

### 比较后向拖尾排序

```powershell
python -m tools.experiments.v10.analyze_local_depth_residual --input-dir output/v10/local_depth_residual --output-dir output/v10/local_depth_residual_ranking
```

在有标签且三组分数均可用的 Car 2D 框内检测器虚拟点上，比较距离、局部深度中值残差和局部平面残差。中值和平面使用相同邻域，残差均取预测减参考。后向拖尾定义为预测深度减 GT 严格大于 2 米。`metrics.csv` 输出各距离段的 AUPRC 和风险最高 10% 的点能覆盖的拖尾比例，同分按比例分配预算。`summary.json` 还汇总按距离分配预算的总体召回。`cases.csv` 列出平面法的高分误报和低分漏报，供回看原图和深度。

### 用真实 LiDAR 给相机射线估深

```powershell
python -m tools.experiments.v10.analyze_lidar_depth_residual --input-dir output/v10/local_depth_residual --output-dir output/v10/lidar_depth_residual
```

从已缓存的 `input_sparse_depth` 读取真实 LiDAR 投影。默认取 `19×19` 邻域，排除中心像素。至少需要 6 个同层测量，它们需占窗口内测量的至少三分之二并围住待测像素。拟合平面在邻点处的最大深度误差需不超过 0.35 米。满足条件才输出参考深度。这个筛选用几何一致性近似判断同一表面，车身实例归属仍未知。KITTI 累积深度只用于评价，沿用 G1A 对输入 LiDAR 像素的排除规则。

`coverage.csv` 记录各距离段能用 LiDAR 打分的点数和拖尾数。`metrics.csv` 在共同有 LiDAR 参考的点上比较 LiDAR 与中值，也在全部可评估的点上比较中值与“有 LiDAR 用 LiDAR、否则用中值”。`points.npz` 保存逐点参考深度、得分及跳过原因。各距离段分别分配 10% 筛除预算的总体召回在 `summary.json` 中。

### 原相机与斜侧相机的双视角对照

```powershell
python -m tools.experiments.v10.analyze_two_views --input-dir output/v10/local_depth_residual --calib-dir E:/litianhong/kitti/training/calib --output-dir output/v10/two_view_residual
```

把同一批原始虚拟点分别投影到原视角和斜侧视角，按点 ID 对应。第二个相机向右 1 米、向上 0.35 米，朝向原相机正前方 25 米处。每个像素保留离相机最近的点。对每个待评分点，在 `7×7` 窗口内统计比它近至少 0.75 米的可见邻点比例，至少需要 6 个邻点。双视角分数是两个比例的平均。局部中值、两个单视角及双视角在同一批有标签且都能评分的点上比较。`points.npz` 保存投影位置、是否被遮挡和逐点分数，`metrics.csv` 保存排名结果。

加 `--more-views` 并指定新输出目录，可补齐左上、左下和右下三个斜侧视角。偏移幅度与右上视角相同。脚本比较单视角、双视角和五视角，其中双视角和五视角各算平均分与最高分。所有方法使用五个视角都能打分的同一批点。

### VPA-V2 可见性、同车邻域与纯平移对照

```powershell
python -m tools.experiments.v10.analyze_vpa_v2 --input-dir output/v10/local_depth_residual --kitti-training-dir E:/litianhong/kitti/training --output-dir output/v10/vpa_v2
```

- A 用原有双视角分数。B 只用待测点自身可见的视角，两边都能打分时才汇总。C 在 B 的基础上只统计落在同一辆车的 KITTI 3D 框内的可见邻点。D 沿用 C 的邻域规则，把右上斜视角换成右移 1 米且朝向不变的相机。每组最多合并两个视角。C 和 D 另与只看原相机、同样限制邻域的对照比较。
- 待测点沿用 G1A 原图的 Car 2D 框归属，邻点按其 3D 位置分配。另统计参考深度落在对应 3D 框（各面外扩 0.3 米）的点。边缘用原图 `7×7` 窗口是否跨出 3D 框的投影轮廓近似。GT 框只供离线诊断。
- `metrics.csv` 比较严格共同样本，另比较 A 与仅平均可见视角的 `B_available`。`coverage.csv` 记录各方法可评分的点和拖尾数。`visibility.csv` 记录两种相机组合下的可见状态及拖尾比例。`support.csv` 记录按邻点数分组的误报率。`summary.json` 保存按帧成对重抽样的 95% 区间。

### 审查 VPA-V2 的样本流失和邻点数量影响

```powershell
python -m tools.experiments.v10.audit_vpa_v2 --input-dir output/v10/vpa_v2 --kitti-training-dir E:/litianhong/kitti/training --output-dir output/v10/vpa_v2_audit
```

直接读取 VPA-V2 逐点结果。`attrition.csv` 按原视角、斜侧、纯平移的顺序记录首次排除原因，`positive_coverage.csv` 按距离和车框区域报告保留情况。`neighbor_controls.csv` 比较邻点数、同车深度分数和按帧交叉验证的组合模型。随机对照从普通邻点里随机抽取与同车邻域相同数量的点，重复 256 次。`view_delta.csv` 记录斜侧分数相对原视角的变化。额外的 LiDAR 一致性检查要求参考点在原 3D 框内，且在 `11×11` 邻域有至少两个框内真实 LiDAR 点与参考深度相差不超过 0.30 米。该检查只用于分组。对交叉验证预测的重抽样固定已拟合的预测值，区间未包含重新训练模型带来的变动。

### VPA-V3-1 同车单视角局部表面

```powershell
python -m tools.experiments.v10.analyze_vpa_v3 --input-dir output/v10/vpa_v2 --kitti-training-dir E:/litianhong/kitti/training --output-dir output/v10/vpa_v3
```

A 直接复用 VPA-V2 的同车单视角分数。B 用相同 `7×7` 可见同车邻点拟合鲁棒逆深度平面，排除中心，去掉与初始拟合相差超过 0.30 米的邻点，保留至少 6 个且占原邻点至少 60% 时重拟合。D 用同一批邻点的深度中值。B、D 都用绝对逆深度残差。C 在各距离段分别对 A、B 转成百分位并取平均，B 缺失时使用 A 的百分位。E 按均匀随机排序的期望计算。

`metrics.csv` 同时给出各方法可评分子集的 AUPRC、共同样本的 AUPRC，以及按各距离段全部评价点的 10% 分配预算时找回的拖尾数。无分点留在总体分母中。`risk_coverage.csv` 记录改变预算时，留下的点里仍有多少比例是拖尾。LiDAR 一致性分组沿用 VPA-V2 审查口径。组合分和单平面的预算召回差值按帧成对重抽样 500 次，固定已计算的分数。

## 没有独立 GT：先做 LiDAR 留出诊断

该模式将原输入投影中 20% 的有效像素深度留出，整像素移除后再推理。
nearest-LiDAR-distance 只从剩下 80% 的真实输入算，GT 不参与任何分数。
query GT 与模型输入在像素上 disjoint；不修改原始文件。
之后用原始 VP angular sampling 流程重新生成点并量化成 float16，
输出必定标记 `DIAGNOSTIC_ONLY`（冒烟时 `SMOKE_ONLY`）。
随机留出反映的是 LiDAR-hit 像素的补全误差，不能代表原始 off-ray VP population。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.v10.export_g1a \
  --detpath /mnt1/litianhong/kitti/training \
  --frame-list /mnt1/litianhong/kitti/ImageSets/val.txt \
  --checkpoint tools/PENet/pe.pth.tar \
  --mode masked --holdout-fraction 0.2 --seed 1024 \
  --max-frames 3 --output-dir output/v10/g1a_masked_smoke

python -m tools.experiments.v10.analyze_g1a \
  --input-dir output/v10/g1a_masked_smoke \
  --output-dir output/v10/g1a_masked_smoke/analysis --bootstrap 20
```

诊断全量导出时删除 `--max-frames 3` 并换新目录 `output/v10/g1a_masked`；
分析器使用新目录并改为 `--bootstrap 1000`。仍然不是正式 G1A gate。

## 输出与验证

```text
output/v10/g1a_*/
  export_config.json          # checkpoint、代码、数据口径、完整帧列表
  export_summary.json         # 全部帧导出成功后才写 COMPLETE
  maps/<frame>.npz            # 原始完整 d_pred/d_rgb/d_depth、权重、熵、input sparse/GT
  virtual_points/<frame>.npz  # 分帧原始行数据，保留未标注 source VP
  frames/<frame>.json         # 计数、分距离coverage、输入与行数据 SHA256
  analysis/
    summary.json
    report.md
    per_frame_metrics.csv     # detector population，空GT帧也保留
    bootstrap_draws.csv       # 各候选的配对 delta AUSE
    figures/
      error_vs_distance.png
      error_vs_uncertainty.png
      sparsification_all.png
      sparsification_detector.png
      ause_by_distance.png
      risk_lift.png
```

采用方案允许的 **NPZ** 而不是新增 Parquet 依赖。`population=0` 表示有可用独立 GT
的像素行（All/foreground/object 分析）；`population=1` 表示实际 source VP 行，
其 `point_id` 为 beta=1 子集中行号。两类行可以对应同一像素，分析时不能混合计数。
缺失 source GT 保存 NaN 并以 `valid_gt=False` 标记；分析不会将它填成零误差。
全部预测和分支图保存在 maps，无需重新跑 PENet 就能继续分析。
`object_class` 来自 GT bbox，非 semantic label；`is_foreground=False`
在无掩码时表示字段不可用，而非断言所有点是背景（配置/报告明确说明）。
配置不同或输入/GT/VP 文件变更时拒绝混用缓存，改用新目录。
重复同一导出命令可断点续跑；配置与输入未变化时跳过完成帧并回读校验 SHA256。

输出判定包括 `EXPLORATORY_STRONG_GO / EXPLORATORY_WEAK_GO / CURRENT_SIGNALS_NO_GO`，
样本缺失则 `INSUFFICIENT_EVIDENCE`。Strong 的项目筛选条件：候选优于 random、
familywise delta CI 上界 < 0、至少两个距离段同时优于 random 和 distance（含40m+），
且 >2m Top10% lift > 1。分箱和 lift 只是描述性筛选，仍需查看样本数与 coverage，
不能将自动分类当作论文显著性结论。

真实数据回读：

```bash
python -c "import json,pathlib; p=pathlib.Path('output/v10/g1a_independent/analysis'); s=json.load(open(p/'summary.json')); print('decision:',s['decision']); print('detector coverage:',s['detector_gt_coverage']); print('best:',s['best_signal']); print('delta CI:',s['bootstrap_ci95']); print('warnings:',s['warnings']); assert (p/'report.md').is_file(); assert (p/'per_frame_metrics.csv').is_file()"
```

bootstrap 是精确的全量 pooled-point 重算，预排序只做一次，复杂度仍与 detector labelled VP
总数乘重复次数成正比。全量数据可能需要较多内存/数小时分析，无法用逐帧 AUSE 均值代替。
先跑三帧估算磁盘与内存；不自动抽样点来节省开销。
本地已验证统计与合成报告；当前本地环境没有 PyTorch/CUDA，真实 PENet 导出需要服务器冒烟验证。

## G1B-D：距离条件米制校准

复用 **完整 independent G1A** 的 `virtual_points/*.npz`；不重跑 PENet、不改检测器、
不修改已有导出脚本或数据。三帧 smoke 不能验证序列迁移，本脚本会拒绝它。

方案采用以下修正与冻结约定：

- fit/calibration/test 序列必须**两两不交**，不能仅检查三者交集为空。
  45 序列划为 27/9/9；至少需要 10 序列。seed=1024，固定生成 1000 个候选划分，
  仅按四段 GT 点数、Car GT 点数、Detector VP 总数平衡，不使用残差或模型指标。
  `split.json` 保存名单，`split_covariates.csv` 保存实际分布；可通过 `--split-file` 复用名单。
- 距离条件是预测几何的 **LiDAR 欧氏距离**；残差是 `d_pred-d_gt` 的**相机 z 深度误差**。
  尺度单位为米，但不是单位射线上的欧氏位移。若射线单位向量相机 z 分量为 `q_z`，
  对应射线位移尺度为 `sigma_z/abs(q_z)`，后续表示实验须另行处理该换算。
- 主比较保留原预测中心：B0 constant RMSE、B1 非单调硬 bin RMSE、B2 单调连续 distance RMSE、
  B3 distance + far LiDAR proximity。每个模型只在 calibration 分区拟合一个全局 tau。
  `tau=sqrt(mean((e/sigma_raw)^2))` 是冻结原始曲线后的高斯 NLL 最优缩放。
- B2 采用 10m bin 的**中心** 5,15,...,75m 作节点。先对 fit bin 二阶矩做按点数加权的
  PAVA 单调回归，再开平方、线性插值。它是简单的经验矩拟合，**没有宣称直接优化连续函数 NLL**。
  节点外端点钳制，不外推；fit bin 少于 100 点时用合格邻节点插值、边缘钳制，
  没有任何合格 bin 时终止。原始尺度下限 0.01m；tau 后只保证正值，不再次截断以破坏校准解。
- R68_distance 拟合 `P68(abs(e))` 后单调插值；tau 使用 calibration 上的 `P68(abs(e)/raw_radius)`。
  它是**经验半径**，不是高斯标准差；只以 68% 覆盖为校准目标，其它高斯覆盖和 NLL 是描述性对照。
- D_std_bias / D_mad_bias 是去偏中心的诊断模型。bias 曲线只用 fit 学习；前者拟合
  `e-b(d)` 二阶矩，后者拟合 MAD，并各用 calibration 做高斯代理的 tau 缩放。
  未去偏的 B2 不能借助 D_std_bias 的覆盖率证明自身有效。MAD 诊断也不保证高斯分布成立。
- B3 只在 `distance>60m` 启用三个 fit LiDAR 像素距离分位组的乘法尺度；
  fit 远点至少 300，组至少 100，否则回退；二阶矩比例向 1 收缩 100 个伪观测，
  因子固定限制在 [0.5,2]。不同组是小型离散表，B3 不要求对 LiDAR 距离连续或单调。
  B3 有自己的全局 calibration tau，因此整体 tau 调整也会影响近处尺度。
- Car 单独拟合仅用于诊断：类别来自 GT 2D bbox ROI，不能在部署时直接选择 Car 模型。
  B4 用 test GT 得到的 bin RMSE 另存为**同样本参考**，不进入部署模型或泛化比较，也不保证是上界。
- 每个 held-out test 序列的 NLL/覆盖与误差曲线均保存；配对序列 bootstrap 用全量点池的
  充分统计量重算，不用序列均值代替。CI 条件于冻结模型，不包含拟合不确定性；是探索性边际 CI。
  全 45 序列的 60m+ LiDAR-minus-distance AUSE 重算沿用 G1A 精确 tie-aware bootstrap。
- 已在 G1A 看过全部序列，因此 test 只对本轮模型拟合留出，不是未经历假设探索的确认性测试。
  PENet 训练重叠仍未审计；累积 GT 与可见子集偏差仍存在。不会自动给 Strong GO：
  `decision=REVIEW_REQUIRED`，需结合 NLL CI、各距离覆盖、逐序列稳定性决定是否进入 S0。

服务器先同步新增的 `calibration_g1b.py`、`run_g1b.py`、`test_g1b.py` 到同名目录，
保留现有 `export_g1a.py`、`metrics.py`。运行不需要 GPU。

```bash
cd ~/VirConv
python -m unittest tools.experiments.v10.test_g1b -v

python -m tools.experiments.v10.run_g1b \
  --input-dir /mnt1/litianhong/virconv_outputs/v10/g1a_independent_full \
  --output-dir /mnt1/litianhong/virconv_outputs/v10/g1b_distance \
  --seed 1024 \
  --bootstrap 1000 \
  --min-bin-points 100 \
  --scale-floor 0.01
```

输出目录必须为空或不存在，避免覆盖冻结结果。需要重跑时换新目录并使用原 `split.json`，
不要根据 test 结果反复换 seed 或选择模型超参数。

主要结果文件：

- `summary.json` / `report.md` / `test_metrics.csv`：held-out 总体与分距离 NLL、覆盖、标准化残差统计。
- `models.json`：fit/calibration 完成后、test 评价前冻结的模型，
  后续可用 `calibration_g1b.predict(model, distance, lidar)` 查表。
- `car_models_diagnostic.json`：Car ROI 独立 fit/cal 的模型；test 中同时评价统一模型与 Car 模型。
- `distance_diagnostics.csv`：fit/cal/test 的 Detector 和 Car 10m bin bias、std、MAD、分位数与偏度。
- `per_sequence_test.csv` / `per_sequence_error_curves.csv`：逐 test 序列稳定性检查。
- `gt_coverage.csv` / `gt_visibility.json`：三分区四距离段的 GT 覆盖，以及有/无 GT 的距离、
  预测深度、LiDAR 像素距离直方图与 ROI 占比。直方图计数全量，分位数用 1m/1pixel bin 中点近似，
  溢出另存，避免把抽样量化误认为全量精确分位数。
- `far_ause_bootstrap_draws.csv`：60m+ 探索性 LiDAR-minus-distance AUSE 重采样值。
- `protocol.json` / `split.json` / `split_covariates.csv`：协议、校验哈希、序列名单与划分分布。
- `figures/`：误差尺度、bias、calibration、标准化残差 density/CDF、各距离残差直方图、冻结尺度曲线。

全量只保留 GT-supported Detector VP 的必要列到 RAM，不重新复制 maps/NPZ。
预计使用数 GB 内存；精确 far AUSE bootstrap 是主要耗时部分，进度每 50 次打印。
本地 CPU 合成端到端与 G1A 回归测试通过；真实全量 G1B 尚需上述服务器命令运行。

## S0-P：几何与 voxel 预算检查（不接训练）

新增 `ray_expansion_s0.py`、`run_s0_geometry_check.py`、`test_s0.py`。
只对原 validation 做预处理统计，不加载 detector、不计算 AP、不修改项目 dataset/voxelizer 文件。
本地没有 torch/spconv，单元测试采用独立 numpy voxel 参考与模拟报告流程；
**真实 baseline 与 project spconv 的等价性需要服务器运行才能确认**。运行脚本没有 numpy 后端 fallback。

冻结实现约定：

- 通过原 `DatasetTemplate.prepare_data()` 生成 reference，保留实际 `ROT_NUM` / `X_TRANS`
  （原 VirConv-T 默认三个视图），LiDAR 分支不展开。原 validation FOV、VP discard、feature encoder、
  range mask、原 spconv voxel backend 完整保留。
- 第二次原流程只临时在 beta 前插入 source ID，beta 始终为最后一列；编码前删除 ID。
  两次重置同一 frame seed，逐视图比较两分支原 voxel tensors/coords/num_points。
  追踪不改项目文件，也不改最终 8 个特征通道；不支持非 MM 后融合、非 8 特征或 validation shuffle。
- G1B lookup 使用原始预测 **LiDAR 欧氏距离**，输出 **camera-z 米制尺度**。
  Raw MM `.npy` 没有原始 uv，因此用原标定 API 从原 xyz 恢复连续 uv/camera-z，**不 round 像素**。
  side 用 `img_to_rect` + `rect_to_lidar`；中心直接保存原 xyz。零半径 side 精确复制原中心，
  避免标定逆变换的末位误差将零半径点送进相邻 voxel。
- Group 保存 `source_vp_id`（原 MM `.npy` 全数组行号）和 `hypothesis_type=0/1/2`（CENTER/NEAR/FAR）。
  原 VP sampler 只对中心采样，返回源 ID，再将同一名单作用于全组；side 不单独随机采样。
  side 在原传感器坐标生成，再用原 X_TRANS 相同参数变换。
  SIMD/GEMM batch 大小可能改变末位，中心变换先检查明确浮点容差，再采用实际 baseline 中心精确值。
- **训练增强未集成。** Shared affine 测试覆盖 rotation/scale/flip/translation；
  validation 使用原 X_TRANS。GT database sampling、局部扰动、pyramid augmentation、场景 swap
  仍须在未来训练接入时独立验证，不得把本次 PASS 当作完整训练增强链 PASS。
- 中心 voxel tensor 完全不变。Side 落到实际中心 voxel 时直接忽略；
  baseline cap 丢弃了中心 voxel 的 group 不允许贡献 side，避免 `r=0` 将被 cap 删除的中心重新加入。
  该排除量、原中心候选 voxel 数和真实 cap 删除量均记录。
- 中心 voxel 的唯一 source bin 按**实际保存的 point slots**的最大来源 support 归属；
  side voxel 按所有有效候选 side 的最大来源 support 归属，并列取较小 bin。
  全组继承原始中心的距离 bin，不用增强后或 side 最终距离。
- 预算只针对 `V_side \ V0`，每 bin `floor(beta * unique_center_voxels)`，默认 beta=0.5。
  按 support 降序、coordinate linear index 升序确定性选择；新 voxel 保存最多原配置的 5 个点，
  按原采样 source 顺序、NEAR 后 FAR 的首次到达顺序截断，报告溢出。
- 最终 hard cap **默认等于原 validation cap（40000）**，原 baseline cap 不改变。
  剩余容量按 bin 原预算比例缩减，largest remainder 分配，并列取较小 bin；
  没有候选的 bin 的剩余 quota 不再转给其它 bin。原中心永远不参加最终容量竞争。
  `--hard-max-voxels` 可明确指定不同的最终容量用于后续容量检查，但脚本不会自动提高，
  也不会据此宣称 GPU/网络可承受。训练的 16000 cap 和训练增强本轮未验证。
- 默认不额外设置 camera-z 上限（原配置未给出此上限）；near z<=0 删除，
  其它 side 受完整 detection xyz range 与 voxel grid 限制。
  如显式给 `--max-camera-depth`，它会进入冻结协议。
- Fixed radius 只读取 G1B **fit** 的 Detector-with-GT population，逐文件校验原哈希，
  对冻结 Distance-R 尺度计算精确中位数；不读 test 残差，不重新拟合，不用 AP 调参。
- `baseline_identity` 是真实预处理输入 tensor 的精确比较；`features_equal` 指 tensor 导出的 CPU mean，
  不指完整网络隐藏特征。完整结果仍为 `REVIEW_REQUIRED`，需检查远处 growth/efficiency 和容量。

服务器同步三个新增 `.py` 文件，然后运行测试和三帧 smoke：

```bash
cd ~/VirConv
python -m unittest tools.experiments.v10.test_s0 -v

python -m tools.experiments.v10.run_s0_geometry_check \
  --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
  --detpath /mnt1/litianhong/kitti/training \
  --frame-list /mnt1/litianhong/kitti/ImageSets/val.txt \
  --g1b-dir /mnt1/litianhong/virconv_outputs/v10/g1b_distance \
  --g1a-input-dir /mnt1/litianhong/virconv_outputs/v10/g1a_independent_full \
  --output-dir /mnt1/litianhong/virconv_outputs/v10/s0_p_smoke \
  --seed 1024 --beta 0.5 --max-frames 3
```

注意这里用**原完整 val.txt**（含没有 annotated depth 的帧），不是 G1A GT-matched list。
`--g1b-dir` 指服务器保存的完整 G1B 结果；`--g1a-input-dir` 必须有完整 NPZ，不是仅下载的 analysis。
三帧 smoke 为 `SMOKE_ONLY`，不作为全量 geometry gate。
Fixed median 每次用同一 fit population 计算，读取/校验可能耗时；不会运行 PENet。

Smoke 的 identity/ray 检查通过后，在新目录跑全量，并复用 smoke 的真实帧 golden reference：

```bash
python -m tools.experiments.v10.run_s0_geometry_check \
  --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
  --detpath /mnt1/litianhong/kitti/training \
  --frame-list /mnt1/litianhong/kitti/ImageSets/val.txt \
  --g1b-dir /mnt1/litianhong/virconv_outputs/v10/g1b_distance \
  --g1a-input-dir /mnt1/litianhong/virconv_outputs/v10/g1a_independent_full \
  --output-dir /mnt1/litianhong/virconv_outputs/v10/s0_p \
  --golden-dir /mnt1/litianhong/virconv_outputs/v10/s0_p_smoke/tests \
  --seed 1024 --beta 0.5
```

每个输出目录必须为空或不存在。首三帧每个视图/半径额外执行 `r=0`、`beta=0` 和重复运行
tensor/metadata 一致性检查；正常 center 保留和每 bin budget/cap 检查对全部帧、全部视图执行。
`--sanity-frames` 可显式增加特殊等价检查帧数，默认 3。

输出：

- 根目录及 `fixed/`、`distance_R/`、`distance_r68/` 的 `summary.json`、`per_frame.csv`、`per_range.csv`。
  CSV 的一行单位是 **frame/view/model**，cap-hit rate 是 frame/view 比例；cap-hit 不等于已截断，
  同时查看 `num_center_voxel_cap_dropped`。汇总比例按总计数计算，不平均逐帧比例。
- 根目录 `report.md`、`protocol.json`、`frozen_lookup.json`：统计表、输入/代码/模型哈希和所有冻结规则。
- `tests/golden_view_*.npz` 与 `golden_manifest.json`：第一帧原流程实际 voxel tensors 的 reference，
  以后用 `--golden-dir` 做真实帧回归。数据/标定/seed/config 不匹配或 tensor 不一致即失败。
- `tests/real_data_invariants.json`：真实数据特殊 sanity checks。
- 首三帧的 `tests/group_sample_*.npz`（每组最多 1000 个来源）、`side_metadata_*.npz`：
  group xyz/uv/z/radius/IDs，以及实际保留 side voxel 的 source IDs/hypothesis types/bin/coords。
  不保存全验证集展开点云，避免再次产生大规模磁盘占用。

优先查看三件事：baseline identity 是否全部通过；40–60 / 60+ 的 unique expansion efficiency 和
hardware keep/growth；多少帧 cap 已满而没有 side capacity。任何失败或远处几乎没有实际 support，
均应先处理几何/预算/容量，不能据此直接进入训练。

## S0-P6A：原训练流程 center 容量统计

只观察原始 `KittiDatasetMM(training=True)` 的训练增强、VP discard、shuffle 和原 spconv
voxelizer。不生成 side，不训练检测器，不修改配置。训练态实际为 **1 view**。
`center_max_voxels=16000`；16k/24k final cap 仅用于算术模拟，不会重新 voxelize center。

先同步新增的 `run_s0_train_capacity.py`、`test_s0_train_capacity.py` 到服务器同名目录。
在服务器仓库根目录运行本地统计逻辑测试，再执行 128 帧 smoke：

```bash
cd ~/VirConv
python -m unittest tools.experiments.v10.test_s0_train_capacity
python -m tools.experiments.v10.run_s0_train_capacity \
  --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
  --data-root /mnt1/litianhong/kitti \
  --frame-list /mnt1/litianhong/kitti/ImageSets/train.txt \
  --output-dir /mnt1/litianhong/virconv_outputs/v10/s0_p6a_smoke \
  --seed 1024 --max-frames 128
```

Smoke 正常结束且 `summary.json` 的 `identity_passed_frame_views=128` 后，再执行全 train：

```bash
python -m tools.experiments.v10.run_s0_train_capacity \
  --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
  --data-root /mnt1/litianhong/kitti \
  --frame-list /mnt1/litianhong/kitti/ImageSets/train.txt \
  --output-dir /mnt1/litianhong/virconv_outputs/v10/s0_p6a_train_capacity \
  --seed 1024
```

输出目录必须为空或不存在。无需 checkpoint、annotated depth 或 G1B 结果。
需要原始训练 infos、MM 点云、calib、database sampling 数据及原训练依赖。
frame list 必须完整匹配原 `ImageSets/train.txt`；不改变 infos 的内部索引顺序。
用独立的局部 RNG 生成固定遍历顺序，smoke 是全量的前 128 帧。
预处理全程保留两个独立 dataset 的 sampler 状态；每帧从相同 Python/NumPy/torch CPU RNG
状态出发，比较关键增强阶段 RNG、增强后点、编码后特征、shuffle 后顺序及两路完整 voxel
tensors/coords/num_points。任一不一致立即失败。全量同样逐帧比较，计算量约为单路径的两倍。

这是单进程原 `__getitem__` 的一次固定 seed 遍历，不创建 DataLoader、batch 或检测模型；
不是对多 worker、多 epoch 训练分布的完整估计。原流程的空 GT 重采样保持不变，CSV 同时记录
`requested_frame_id`、实际 `frame_id` 和 `preprocessing_attempts`，汇总列出重采样和实际唯一帧数。

输出：`summary.json`、`per_frame_view.csv`、`per_range.csv`、`report.md`、`protocol.json`，
以及默认前 128 个请求的 `rng_stage_checks.jsonl`（可用 `--rng-log-frames` 调整保存量，
不会减少实际一致性检查）。不保存大规模中间点云。

优先读 `center_cap_hit_rate`、`raw_center_voxels.p50`、`realizable_growth_16k.p50`、
`growth_zero_rate_16k`、`budget_full_fulfillment_rate_24k`。Cap-hit 严格用 raw>16000；
保留数来自原 voxelizer 输出，同时报告与 min(raw,16000) 不符的次数。
距离 composition 是增强后有效输入点的欧氏距离；raw/kept voxel 使用固定几何中心距离段，
不会因点截断改变归属。距离保留率是 secondary diagnostic。

空 center 的 growth 为 null，增长比例分母只含非空 center，并明确报告空帧数。
`floor(0.5N)` 在奇数 N 下略小于 0.5，因此同时报告严格 `growth_eq_05_rate_*` 与
`budget_full_fulfillment_rate_*`。24k 能容纳理论预算由 center<=16k 直接保证，
不是实际 side 保留效果的实验发现。0.20/0.30 仅为工程 screening 参考，不自动判研究方向 NO-GO。

## S0-P6B：128 帧完整训练增强与真实 side support

冻结 **训练 Center16k + FinalMM24k、beta=0.5、alpha=1、seed=1024**。
三个模型沿用 S0-P：Fixed=0.8901527591024749m、Distance-R、Distance-r68；不重新拟合或调参。
不训练检测器、不运行 GPU forward/backward、不计算 AP。
验证态 **Center40k → FinalMM60k** 只记录为候选协议，尚未实现，需后续 runtime 验证。

同步新增的三个文件到服务器 `tools/experiments/v10/`：
`group_trace_s0.py`、`run_s0_group_check.py`、`test_s0_group_check.py`，并保留现有 v10 依赖。
服务器命令：

```bash
cd ~/VirConv
python -m unittest tools.experiments.v10.test_s0_group_check

python -m tools.experiments.v10.run_s0_group_check \
  --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
  --data-root /mnt1/litianhong/kitti \
  --frame-list /mnt1/litianhong/kitti/ImageSets/train.txt \
  --frozen-lookup /mnt1/litianhong/virconv_outputs/v10/s0_p/frozen_lookup.json \
  --output-dir /mnt1/litianhong/virconv_outputs/v10/s0_p6b_smoke \
  --seed 1024 --max-frames 128
```

要求输出目录为空或不存在；需要原训练 infos、database sampling 的 MM 对象文件及这些对象
**源帧**的 `training/calib/<image_idx>.txt`。DB metadata 缺失 `image_idx` 或 source calibration
缺失会直接失败，绝不改用 target calibration。使用现有 S0-P 的冻结 lookup，不读取 G1A 全量 NPZ。
第一次调试可改成 `--max-frames 2` 并使用独立目录，但结果标记 `SMOKE_ONLY`，不替代 128 帧。

实现只在实验脚本中生成原函数的私有追踪副本，不修改 pcdet 文件或全局模块：

- 原 8 个 center 特征、采样与增强 RNG 保持不变；第 9 列为 float32 精确 ID，仅用于元数据追踪。
  ID 不参与 pyramid 的非 XYZ 特征重映射，并在原 voxelizer 入口移除。
- 原函数依旧决定删除、抽样、对象归属和排序；side 不增加 stochastic decisions。
  local noise 重用 center 的 point mask 和原选中变换；pyramid swap 重放同一仿射映射。
  重复/分支保留独立 trace ID，同时保存原 source lineage。场景 swap 也以 center 的分支为准。
- DB 点先恢复源场景坐标并用 source calibration 展开，再跟随原对象 placement、LA sampling
  和 occlusion discard。日志保存 source frame、calibration 数组与 DB 输入点的 SHA256。
- 每个增强/编码/处理阶段及最终输出均与独立原 dataset 做点/特征/顺序/RNG 对照；sampler
  状态连续推进。正常 center prefix、r=0、beta=0 都进行 tensor/coords/num_points/mean-feature
  等价检查。disabled 对照为不合并 side 的原路径与追踪路径完整输出。
- side 继承最终 center 的非 XYZ 特征；预算、所有权和选择规则沿用 S0-P，不把原 center
  cap 排除的 group 恢复为 side。原 center voxel tensors 不重新 voxelize。
- 用原 `collate_batch` 组装 Batch=2，检查每个样本的原 center 输出与有限 mean features；
  这仅证明 CPU 数据结构可组 batch，不代替 P6C 的 GPU forward/backward。

输出 `summary.json`、`protocol.json`、`report.md`、`frozen_lookup.json`：原配置/哈希、冻结参数、
指标定义、baseline invariance、DB source checks、模型 side support、预算和容量统计。
`per_frame_view.csv` 每个 frame/view/model 一行；`per_source_range.csv` 与 `per_augmented_range.csv`
分别统计 source sensor 距离和增强后 voxel 几何中心距离；不能混用。
保存所有 128 请求的 `rng_stage_checks.jsonl`、`db_source_checks.jsonl`；原空 GT 重采样保持不变，
CSV 记录 requested/returned frame 和 attempts。首三帧保存小规模 group/lineage NPZ 样本。

`tests/operator_coverage.json` 分开报告随机遍历与定向补测。随机触发数为零的算子会在隔离的
原项目算子上运行固定输入的 native directed case；只在复制的测试配置中强制概率/阈值，
不改 128 帧的原配置，不靠扩大随机样本补覆盖。任何 center/RNG/group 不一致直接失败。
`tests/batch_checks.json` 保存各模型 CPU Batch=2 的 center 一致性。

128 帧结构检查通过、DB VP 有覆盖且两个距离定义下 Distance-R/r68 的 40m+ support 均非零时，
输出 `STRUCTURAL_PASS_SUPPORT_REVIEW`。这表示结构条件通过；附件中的“实质 support”未给数值阈值，
因此不擅自设阈值，应阅读实际 counts/growth 后按冻结的五条规则判 P6B GO。
覆盖缺失、40m+ support 为零或实际 hardware 限制则为 `REVIEW_REQUIRED`，具体原因见 summary。
这是结果复核，不新增实验 gate；通过后进入 P6C 的 A+C、20–50 iter GPU smoke。当前 GPU batch 协议见下文。

本地测试的扩展模块和几何 fixtures 仅验证 Python 增强链及私有追踪副本，不是服务端替代 backend。
服务器 P6B 使用原 spconv voxelizer、原标定与原 compiled geometry；真实 128 帧检查必须实际运行。

## P6C：真实单 GPU forward/backward

入口 `run_s0_gpu_smoke.py`，A=原始 baseline，B=Fixed，C=Distance-R，D=r68。
先 A/C 各 30 iter，前 5 iter warmup；A/C 配对通过后 B/D 各 5 iter，前 1 iter warmup。
3080 Ti 上原 Batch=2 的 A 第8次 forward OOM，现统一改为 Batch=1、seed=1024、FP32、workers=0。
每帧一次 optimizer step，不启用梯度累积；后续 A/B/C/D screening 同样使用 Batch=1。
脚本只在运行时覆盖 BATCH_SIZE_PER_GPU，不修改原 YAML；原始配置和实际配置均写入 protocol。
每 epoch 的 scheduler 步数改为 len(dataset)，匹配 Batch=1；学习率等其他参数保持原值。
原优化器、原完整 epoch 长度的 scheduler、梯度裁剪和
optimizer step 均实际执行。不会保存 checkpoint 或做评估。Center16k 不变，仅 MM side 最终上限24k。

初始化必须显式选择：`--init random` 为 seed1024 从头初始化；或
`--init checkpoint --checkpoint /真实路径/detector.pth` 为完整 detector 权重初始化，
使用原 spconv 权重布局转换并严格检查，优化器与 schedule 从头开始，不是断点恢复。
后续 S0 screening 必须沿用同一选择。PENet checkpoint 不能用于这里的 detector 初始化。

下面命令采用从头初始化；若计划使用 detector 初始 checkpoint，请在所有组统一替换初始化参数。
在同一 shell 中执行，输出目录必须为空；一个 variant 一个独立进程，避免缓存影响另一组峰值。

```bash
cd ~/VirConv
python -m unittest tools.experiments.v10.test_s0_gpu_smoke
run_p6c() {
  CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.v10.run_s0_gpu_smoke \
    --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
    --data-root /mnt1/litianhong/kitti \
    --frame-list /mnt1/litianhong/kitti/ImageSets/train.txt \
    --frozen-lookup /mnt1/litianhong/virconv_outputs/v10/s0_p/frozen_lookup.json \
    --variant "$1" --iters "$2" --warmup "$3" --init random --seed 1024 \
    --output-dir "/mnt1/litianhong/virconv_outputs/v10/s0_p6c_bs1_$1"
}
run_p6c A 30 5 && run_p6c C 30 5
python -m tools.experiments.v10.compare_s0_gpu_smoke \
  --runs /mnt1/litianhong/virconv_outputs/v10/s0_p6c_bs1_A \
         /mnt1/litianhong/virconv_outputs/v10/s0_p6c_bs1_C \
  --output-dir /mnt1/litianhong/virconv_outputs/v10/s0_p6c_bs1_ac
```

得到 `AC_PASS` 后，在同一 shell 中继续：

```bash
run_p6c B 5 1 && run_p6c D 5 1
python -m tools.experiments.v10.compare_s0_gpu_smoke \
  --runs /mnt1/litianhong/virconv_outputs/v10/s0_p6c_bs1_A \
         /mnt1/litianhong/virconv_outputs/v10/s0_p6c_bs1_B \
         /mnt1/litianhong/virconv_outputs/v10/s0_p6c_bs1_C \
         /mnt1/litianhong/virconv_outputs/v10/s0_p6c_bs1_D \
  --output-dir /mnt1/litianhong/virconv_outputs/v10/s0_p6c_bs1_all
```

各组 `protocol.json` 记录配置、源码哈希、初始权重哈希、初始化与GPU信息；
`iterations.jsonl` 记录实际帧、原始 center 哈希、每次耗时、峰值和 LiDAR/MM 两分支
`x_conv1/2/3/4` active sites。计数在 backbone 输出时读取，仅保存整数，不保留 GPU tensor。
`summary.json`/`report.md` 排除 warmup 后汇总耗时，显存峰值含 warmup。
loss/grad/更新后权重/梯度范数非有限或 CUDA 错误立即失败，保存 FAIL summary 和之前完成的日志。

Data time 是串行读取、增强、追踪与 side 审计构造的总时间；B/C/D 包含 P6B 追踪开销，
不能当作最终多 worker 训练吞吐。GPU 各阶段在 CUDA synchronize 边界用墙钟计时；
`iter_ms` 为 data/H2D/forward/backward/optimizer 耗时之和，排除诊断扫描，
`observed_wall_ms` 含诊断。显存峰值含诊断开销，单位 bytes，报告转换 GiB。
汇总脚本检查同一配置/运行环境/初始权重，以及相同请求帧/实际返回帧/center 张量；
A/C 要求同样迭代数与 warmup。四组均通过才输出 P6C GO，随后直接进入既定 S0 screening。
旧 Batch=2 的结果不可混入当前比较；汇总脚本会拒绝。
CPU 单测仅验证数据选择与汇总逻辑；不能代替服务端真实 CUDA 检查。

P6B 汇总新增 `eligible_conditioned_valid_side_rate`，分母为
`2 * (num_center_points - num_center_cap_excluded_groups)`，无需改变 side 生成或预算。

## 正式 S0 screening：A/B/C/D、BS1、seed1024

已下载的四组 P6C 重新配对复核为 GO，真实 GPU 为 RTX 3080 Ti（附件中的3090为笔误）。
不再运行前置 gate，直接开始训练。入口 `train_s0_screening.py`；生产数据路径 `s0_dataset.py`。

冻结原配置的60 epoch、LR=0.01、原优化器/one-cycle schedule、Batch=1、无梯度累积、workers=0。
初始化从各组已通过的 P6C protocol 读取，并核对初始权重 SHA256；不自动使用 smoke 更新后的权重。
每 epoch 为 len(train dataset) 次 optimizer step，3712帧时共222720步。
各组独立维护相同预处理 RNG 流，隔离 detector 随机流；epoch顺序由 RandomState(1024+epoch_index)
生成。不修改原 pcdet 或 YAML，不调整 ROI、cap、LR 等参数来补显存。

训练 A 保持原 native 路径。B/C/D 只计算当前 variant 的3点 group，关闭 stage/DB 哈希、增强覆盖
计数、几何一致性扫描、重复 voxel identity 审计和 lineage 输出。必要的 group ID 与增强变换仍保留，
包括 source-calibration DB、local noise、pyramid swap、scene swap 和 VP discard。既有 P6B/P6C
默认审计路径保持开启。CPU 回归逐项比较 production 与 audited voxel 输出及 RNG，不增加服务器 gate。

训练 Center16k，B/C/D FinalMM24k。评估沿用原三视角 X_TRANS、native center cap40k，
B/C/D FinalMM60k；半径在原 sensor 坐标计算，side与center共同跟随评估变换，不在变换后重新查半径。
评估60k路径在正式screening中实际执行，此前P6C只验证了训练24k，不宣称已测过评估显存。

```bash
cd ~/VirConv
python -m unittest tools.experiments.v10.test_s0_screening
run_s0() {
  CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.v10.train_s0_screening \
    --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
    --data-root /mnt1/litianhong/kitti \
    --frozen-lookup /mnt1/litianhong/virconv_outputs/v10/s0_p/frozen_lookup.json \
    --p6c-dir "/mnt1/litianhong/virconv_outputs/v10/s0_p6c_bs1_$1" \
    --variant "$1" \
    --output-dir "/mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_$1"
}
run_s0 A && run_s0 B && run_s0 C && run_s0 D
```

输出目录需为空；中断后对同组命令显式追加 `--resume`。latest.pth 每完整 epoch 原子更新，
checkpoint 保存 model/optimizer、两个DB sampler状态、CPU preprocessing/model与CUDA RNG。
恢复从最新完整 epoch 开始，重做未完成 epoch，不从迭代中间恢复。配置、脚本、数据与GPU环境
必须保持一致。每10 epoch另存固定 checkpoint；若在周期验证时中断，恢复后先完成缺失验证。

主比较固定 `checkpoints/epoch_60.pth`，不按最高AP挑模型。每10 epoch验证overall KITTI Car
3D AP_R40 Easy/Moderate/Hard，保存验证 predictions.pkl、metrics.json、report.txt。
第60 epoch另外输出0–20、20–40、40–60、60m+、40m+的分距离 AP，以及定位误差和匹配覆盖率。
距离定义为LiDAR box-center欧氏距离，半开区间；GT与预测分别按自身距离归属，区间外标ignored，
保留KITTI difficulty/DontCare规则。分距离AP为自定义诊断，不是官方榜单指标，边界误差可能影响归属。
定位误差采用Moderate Car GT、按预测score递减一对一匹配、3D IoU>=0.7后的abs(camera-z error)，
同时记录eligible GT和matched GT数，避免只看成功匹配目标的误差。

四组训练完成后：

```bash
python -m tools.experiments.v10.compare_s0_screening \
  --runs /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_A \
         /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_B \
         /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_C \
         /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_D \
  --output-dir /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_comparison
```

汇总脚本核对初始权重、训练步数、配置、数据和脚本哈希，输出overall/range AP与B-A、C-B、D-B
等差值，保存AP-vs-epoch CSV；有matplotlib时保存独立PNG曲线。不会自动用微小正差宣称方法GO，
单seed不提供显著性结论。根据C/D相对B在40m+的效果与baseline训练质量作方向判定，不再加q/free-space
等方法变量救方向。下载每组protocol/summary/epochs.jsonl和eval/epoch_60结果，以及comparison目录。

若第60 epoch 已保存完整 predictions.pkl，但后续指标计算失败，使用独立补评估入口：

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.v10.finish_s0_evaluation \
  --run-dir /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_A \
  --data-root /mnt1/litianhong/kitti
```

将A换为实际失败组。脚本校验epoch60 checkpoint步数、验证info哈希、预测数量与帧顺序；
直接复用预测，重新计算overall/range AP和定位误差，补齐summary/status及epoch60日志。
不会加载网络或重新推理，不修改原protocol；保存evaluation_repair.json记录预测与新评估源码哈希。
本次print_str默认值错误由复制函数时遗漏__kwdefaults__导致，现已保留keyword-only默认值。
修复后的每组final metrics记录evaluator_sha256；汇总要求评估版本一致，训练源码仍严格一致。
仅修复评估后无需用--resume恢复训练；旧训练protocol保留原始评估源码哈希。

需要观察训练末期波动时，在新组训练命令追加 `--save-tail`：第50–60 epoch每轮保存
`checkpoints/epoch_N.pth` 和 `eval/epoch_N/metrics.json`（overall AP）；第60 epoch仍计算完整
range/localization指标并作为主比较。该选项只增加观测，不改变训练步数、LR或固定终点。
断点恢复时需继续带上同一个 `--save-tail`，汇总曲线包含新增轮次。
比较脚本只兼容已审核的原版与本次观测版两个确切训练源码哈希，其他训练源码差异仍拒绝。
实际源码哈希始终原样保存在protocol，未改写历史训练记录。

已完成旧组的51–59 epoch检查点不能从latest/epoch60反向恢复。若服务器没有另存，
补齐只能从epoch50 checkpoint另行回放末10轮，需恢复optimizer、DB sampler和RNG，并保留原结果。
中间epoch优于同期A不代表优于A的epoch60；不能事后挑C的best与A的final作主结论。

## S0 结果诊断：同一 GT 上的框误差与分数统计

四组完成后使用 `diagnose_s0_predictions.py`，固定读取各组 `eval/epoch_60/predictions.pkl`。
不加载 checkpoint、不运行检测器、不重新训练，也不改写原始结果。依赖四组 protocol/summary、
KITTI validation infos 和 training/calib；不读取图片或点云。使用项目原生 CUDA 3D IoU，
因此请在现有 `spconv2` 服务器环境运行，GPU 只用于计算框重叠。

```bash
cd ~/VirConv
CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.v10.diagnose_s0_predictions \
  --runs /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_A \
         /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_B \
         /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_C \
         /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_D \
  --data-root /mnt1/litianhong/kitti \
  --output-dir /mnt1/litianhong/virconv_outputs/v10/s0_prediction_diagnosis
```

输出目录必须为空。可选 `--max-frames 16` 只用于快速运行检查，另用新输出目录；
未覆盖全部验证帧时 summary 标记 PARTIAL，不能作为完整诊断结论。常规直接运行上述全量命令即可。

输出：

- `report.md`：Moderate 分距离匹配计数、同 GT 的参数误差差值、原生分数阈值统计。
- `summary.json`：Easy/Moderate/Hard、各距离段，以及 B-A/C-A/D-A/C-B/D-B 配对误差和状态转移。
- `gt_errors.csv`：逐 GT、逐组、逐难度的匹配、分数、带符号误差与遮挡/截断信息；空误差表示未匹配，不能当作零。
- `regression_examples.json`：20m+ 中参考组严格匹配而目标组失去严格匹配的案例，保留帧号/GT 索引。
- `protocol.json`：预测、原运行协议、GT infos、实际读取的 calibration 和分析源码校验信息。

匹配规则明确区分：

1. 几何诊断采用无分数的一对一全局指派，依次最大化 IoU>0.7 数、IoU>0.5 数、IoU 总和。
   因此严格/宽松匹配嵌套，但它不是官方 AP 的匹配，也不是单独最大化 IoU>0.5 的召回。
   只使用当前 KITTI 难度下有效的 Car GT 和有效预测框，距离按 GT LiDAR 几何中心划分。
2. 分数阈值 0/0.5/0.7/0.9 的 TP/FP/FN 直接调用原生 `compute_statistics_jit(metric=2)`；
   原生忽略 GT/预测规则完整保留，当前原生实现仅在二维 metric=0 中使用 DontCare 区域抑制。
   这部分是整体统计，不进行模型或分数阈值选择。阈值0也只代表保留下来的所有预测框。
3. 参数误差比较使用两组都匹配到的同一 GT 子集，同时报告完整 GT 的 strict/loose/missing 转移。
   camera-y 使用几何中心（bottom_y-height/2），camera-z 为前向误差；尺寸顺序是 length/height/width；
   航向差环绕到 [-180,180) 度。CSV 保留带符号误差，summary 比较绝对误差。
4. 高分宽松框压过低分严格框只记为局部排序线索，不能单独解释全局 AP。
   Easy/Moderate/Hard 是重叠 GT 集合，不能相加；60m+ 样本极少；最终预测中已经删除的候选无法恢复。

下载整个诊断目录即可进行下一轮分析。无需下载或上传 checkpoint。
本地 CPU 验证：`python -m unittest tools.experiments.v10.test_s0_prediction_diagnosis -v`。
测试中的 IoU 后端是已知矩阵；匹配、坐标、原生统计源码和文件输出被验证，但不替代服务器 CUDA 运行。

## 原生 PR / R40 采样分解（无需重新训练）

诊断结果出现严格匹配数量差很小、AP 差相对较大时，运行 `export_s0_pr.py`。
固定 epoch60、Car Moderate、3D IoU=0.7，复用上述输入校验和预测文件。
只调用原生 eval_class，使用私有函数命名空间旁路记录中间量，不改原生评价模块或评价算法。
GPU 仅运行原生 IoU，输入只需要 validation infos 和已有 predictions.pkl，不需要图像/点云/calib/checkpoint。

```bash
cd ~/VirConv
CUDA_VISIBLE_DEVICES=0 python -m tools.experiments.v10.export_s0_pr \
  --runs /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_A \
         /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_B \
         /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_C \
         /mnt1/litianhong/virconv_outputs/v10/s0_screening_bs1_D \
  --data-root /mnt1/litianhong/kitti \
  --output-dir /mnt1/litianhong/virconv_outputs/v10/s0_native_pr
```

新目录输出 `A_pr.json/csv` 到 `D_pr.json/csv`、`summary.json`、`report.md`、`protocol.json`；
安装 matplotlib 时还生成 `native_pr.png`。不重新运行上一轮几何诊断，无需再下载 checkpoint。

JSON 保存原生 compute_fp=False 分支用于选阈值的全部 TP scores、TP/FN/有效 GT 数、实际阈值、
41 槽位原生 precision/recall；CSV 逐槽位记录分数阈值、TP/FP/FN、原始 precision、插值 precision、
实际 recall 和该槽位的 AP 贡献。第0槽不计入 R40，未生成的槽位保持原生零值。

四组重算 AP 必须与原 summary 的 Car_3d/moderate_R40 在绝对 1e-6 个 AP 点内一致；
否则 summary 标记 FAIL，保留已导出的证据并拒绝输出差值分解。正常完成为 COMPLETE。
分解 B-A/C-A/D-A/C-B/D-B：双方都有的槽位差、仅目标组有的槽位项、仅参考组有的槽位项，
三项之和必须严格回到原 AP 差（浮点容差 1e-10）。

这只是原生 R40 的代数分解，不是因果归因。共同槽位不表示共同分数阈值或完全相同实际 recall；
slot/40 只是名义网格标签，且插值 precision 会受到后续槽位影响。某组多一个采样项不代表评价错误，
不据此修改官方指标、选择其他 checkpoint 或宣布模型已获得收益。单 seed 的限制仍然保留。

CPU 测试：`python -m unittest tools.experiments.v10.test_s0_pr -v`。
测试使用已知 IoU，运行原生评价源码验证旁路前后 PR 完全相同、空预测、R40 排除第0槽、
代数分解和 AP 不一致时阻止结论；服务器真实 CUDA 与原 AP 的一致性由运行时检查确认。

## 4090 独立 BS2 训练配方

新增 `train_s0_screening_bs2.py`：seed1024、真实两帧、AdamW、3轮 warmup + 余弦下降。
原 BS1 入口保留。上传清单、完整运行/恢复命令与比较边界见 [README_BS2.md](README_BS2.md)。
