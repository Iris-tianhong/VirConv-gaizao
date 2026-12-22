# V9-VIS：道路几何相似性与远距离补全可靠性可视化

复用冻结的 R0.5 / R1 / R1-E NumPy 实现。无训练、无检测器推理。依赖仅为 NumPy 和 Matplotlib，使用 Agg 后端，可在无桌面的服务器运行。

## 阶段 A：全部 CSV 的离线统计

在 VirConv 项目根目录执行（以下为 Bash）：

```bash
python -m tools.experiments.v9.road_visualization.geometry_analysis \
  --r1_dir output/v9/road_completion_r1_holdout/frame100 \
  --r1e_dir output/v9/road_completion_r1_extreme/frame100 \
  --output_dir output/v9/road_visualization/analysis
```

输出目录必须尚不存在，避免覆盖既有结果。脚本读取两组 `per_holdout.csv`、`per_patch.csv`、`summary.json`，核对 fold 是否完整、patch 误差是否一致以及冻结参数是否匹配。frame_id 以字符串读取，保留前导零。

输出：

- `similarity_vs_error.csv`：全部 patch × method 记录，fold 先聚合为 patch，再统计。
- `similarity_bins.csv`：固定分桶的样本数、有效数、无效率、median、P90、MAE>0.2m 和 MAE>1m 的比例；误差率分母为有效 patch。
- `distance_vs_error.csv`、`source_distance_vs_error.csv`：按距离带和直接来源间距分组。
- `selected_cases.csv`：固定规则选择最多 12 个不重复帧，附重建所需隐藏点坐标和各方法预测。
- `similarity_error.png`、`propagation_error.png`、`coverage.png`。
- `summary.json`、`report.md`：总体统计、原实验汇总、输入哈希、缺失类别与科学解释限制。

四点 target 留一后只有三个点，此时 R0.5 的 `similarity_weight` 实际表示来源连续性，因此不会将它再次作为 target-neighbor 相似度展示。极稀疏 target 不展示可靠法向量。

选例规则冻结：A 的 Sparse patch MAE≤0.05m；B/C 的 patch MAE 方法差至少 0.02m；E 的来源权重≥0.75 且 patch MAE>0.2m。每类优先选接近类内中位数的 patch，C/E 的第二例选极端失败。D 覆盖 N=1/2/3，优先有效预测；F 选择无法预测的 patch。按 A→F 依次选，不重复帧；不足则记录缺失，不补凑。展示 fold 优先选择同样满足成功/失败方向的中位误差 fold。规则仅用于诊断案例选择，不是新可靠性门槛。

**CSV 的能力边界**：R1-E 只保存单步 `source_gap_patches`，未保存最初 seed；阶段 A 的累计链长留空（NaN），不会将单步间距伪装为累计长度。R1-E 未保存来源夹角和边界差，这些指标也留空。完整 H1 相邻可靠源几何分布无法仅凭旧 CSV 恢复，报告明确记录该限制。总体统计始终先于选例，阶段 B 的案例不替代总体结论。

## 阶段 B：仅重建选中的案例

```bash
python -m tools.experiments.v9.road_visualization.render_cases \
  --velodyne_dir /mnt1/litianhong/kitti/training/velodyne \
  --ground_dir /mnt1/litianhong/kitti/training/ground_patchworkpp \
  --cases_csv output/v9/road_visualization/analysis/selected_cases.csv \
  --output_dir output/v9/road_visualization/figures
```

使用与原实验完全相同的 `.bin` 和 mask。若原实验只有一种 ground source，脚本会严格检查来源相同；混合来源的旧汇总无法确定单帧来源时，会拒绝未验证的重建。不会静默将缺失 mask 当作同一输入。

每例先移除 target，重建其上游冻结链，再删去该 fold 的隐藏点重算当前 target。点数、隐藏点坐标顺序、方法是否可用、预测高度和绝对误差均须与 CSV 一致（绝对容差 1e-6m）。不一致的案例记录失败并使命令非零退出。

每例输出：

- `density.png`：完整 13×8 网格，包含零点格，5–70m / -8–8m；可靠源与传播箭头仅使用上游观测。原始点数图注明包含隐藏点，只用于描述采样密度。
- `geometry_consistency.png` / `.csv`：独立可靠 source-source、传播链 source-source、保留点 target-neighbor 分开，边界高度差在公共边界计算。
- `surfaces_3d.png`、`surfaces_side.png`：0.25m 表面采样，显示可用道路点和隐藏测量点。灰色是原始 LiDAR 上下文（可能含道路），不会误标为全部非道路。预测面标为估计而非新增测量；所有方法使用相同坐标范围，注明显示纵横比不代表等比例长度。不可用面明确标注 unavailable。
- `height_profile.png`：上游逐 patch 链、target 的各估计曲线和真实离散观测。曲线在隐藏点的横向 y 处取样，散点来自整个横向带，二者含义在图例标明。
- `reconstruction.json`：输入点、隐藏点、系数、诊断、逐方法一致性结果及原始文件哈希。

总目录输出 `reconstruction_checks.csv`、`selected_geometry_consistency.csv`、`selected_propagation_error.png`、`summary.json`。累计链长定义为 target patch 索引减去最初 seed 对中第一个 seed 的索引，同时保存第二个 seed 之后的实际传播步数。所有累计链统计明确限定为选中 fold，不能作为全体 patch 链长误差分布。

## 验证

```bash
python -m unittest tools.experiments.v9.road_visualization.test_road_visualization
```

覆盖：两套原始留一协议的预测一致性、holdout 隔离、错误 CSV 拒绝、极稀疏法向量屏蔽、不可用预测、patch 统计与固定选例、合成 `.bin`+mask 的端到端 PNG 渲染。需要真实 KITTI 文件才能完成真实案例的阶段 B 核对。

本实验不输出新的 GO/NO_GO，不调整补全算法或相似性门槛；LiDAR 几何不等价于 RGB 道路纹理证据。

## 中文图片

绘图入口默认使用中文标题、坐标和图例。Windows 使用微软雅黑；Linux 请安装 Noto Sans CJK SC 或文泉驿中文字体后再运行。

已下载的英文结果对应中文版在 `output/v9/road_visualization/chinese/`，保持 `analysis/`、`figures/` 和各案例子目录结构。原英文 PNG、CSV 和 JSON 均保留。

总体统计图和几何一致性图从保存的数据重绘；本机没有原始点云的案例图只替换原图的文字标注区域，保留原点云与表面，不重新估计道路。三维图保留数学坐标符号 x/y/z 和刻度，在中文标题中解释方向与米制单位。`chinese/localization.json` 保存原图哈希和处理说明。

Windows 本地批量标注工具为 `ocr_chart_labels.ps1` 与 `localize_downloaded_figures.py`，使用系统离线文字识别和本机中文字体，不上传图片。后续有原始点云时，直接运行阶段 B 即可从原始数据输出完整中文图。
