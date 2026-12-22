"""Chinese chart labels shared by the plotters and downloaded-chart relabeling."""

METHOD_LABELS = {
    'sparse_fit': '稀疏点拟合', 'neighbor': '邻居平面外推',
    'similarity_guided': 'R0.5连续性引导', 'recursive_r05': 'R0.5递归传播',
    'nearest_n4_local': '最近局部面（至少4点）',
    'nearest_n20_seed': '最近可靠种子面（至少20点）',
}

LABELS = {
    'Source-source': '来源之间', 'Target-neighbor (>3 input)': '目标与邻居（输入多于3点）',
    'median_mae_m': '误差中位数', 'p90_mae_m': '误差第90百分位',
    'failure_rate_on_valid': '失败率（误差>0.2米）',
    'catastrophic_rate_on_valid': '灾难率（误差>1米）',
    'patch scatter': '道路块误差散点', 'median / P90': '误差中位数与第90百分位',
    'failure / catastrophe': '失败率与灾难率', 'Continuity weight': '几何连续性权重',
    'Patch MAE (m)': '道路块平均绝对误差（米）', 'Rate on valid patches': '有效道路块中的比例',
    'Target patch center x (m)': '目标道路块中心的前向距离（米）',
    'Immediate source-target gap (m)': '直接来源与目标的间距（米）',
    'Patch MAE P90 (m)': '道路块误差的第90百分位（米）',
    'Observed / target': '已观测道路块或目标道路块', 'Source chain available': '具有可用传播链',
    'CSV coverage (empty grid cells not in CSV)': '道路块覆盖数量（不含零点网格）',
    'Ego': '自车', 'LiDAR forward x (m)': '激光雷达前向距离 x（米）',
    'LiDAR lateral y (m)': '激光雷达横向距离 y（米）',
    'Fig.1 Density: boxes = upstream reliable seeds; arrows = upstream chain; counts include hidden point':
        '图1 道路点密度：蓝框为上游可靠种子，箭头为上游传播链；点数包含隐藏点',
    'reliable_source_source': '独立可靠来源之间', 'chain_source_source': '传播链相邻来源之间',
    'target_neighbor_retained_only': '目标与邻居（仅用保留点）',
    'angle_deg': '法向量夹角（度）', 'boundary_gap_m': '公共边界高度差（米）',
    'rmse_m': '平面拟合均方根误差（米）', 'slope_change': '局部坡度变化',
    'Shared boundary x (m)': '公共边界的前向位置 x（米）',
    'Fig.2 Geometry consistency (selected lateral band; target uses retained points only)':
        '图2 道路几何一致性（选定横向带；目标只使用隐藏点以外的保留点）',
    'Sparse Fit': '稀疏点拟合', 'Neighbor': '邻居平面外推', 'R0.5 Guided': 'R0.5连续性引导',
    'Nearest N>=4': '最近局部面（至少4点）', 'Nearest seed': '最近可靠种子面',
    'Original LiDAR context': '原始激光雷达背景点', 'Retained road': '保留的道路测量点',
    'Hidden measurement': '隐藏的测量点', 'x (m)': '前向 x（米）',
    'y (m)': '横向 y（米）', 'z (m)': '高度 z（米）',
    'Fig.3 Estimated surfaces, NOT new measurements. Axes in meters; display aspect not metric (no z rescaling).':
        '图3 彩色表面为模型估计，并非新增测量点；坐标单位为米，显示纵横比不代表等比例长度',
    'Retained road (full band)': '保留的道路点（整个横向带）', 'Holdout': '隐藏测量点',
    'Upstream chain at holdout y': '上游传播链（在隐藏点横向位置取剖面）',
    'Height z (m)': '道路高度 z（米）',
    'Fig.4 Height profile: observed points are measurements; curves are estimates, not GT':
        '图4 道路高度剖面：散点为真实测量，曲线为模型估计，并非真值',
    'Cumulative patches from first seed': '从最初种子起累计的道路块数',
    'Selected fold absolute error (m)': '选中留一试验的绝对误差（米）',
    'Fig.6 Selected illustrative folds only; NOT population chain-error statistics':
        '图6 仅展示选中案例；不代表全体道路块的传播链误差分布',
    'Cumulative chain length unavailable in CSV.': '原始CSV未保存累计传播链长度。',
    'Stage B reconstructs it for selected cases only.': '第二阶段仅为选中案例重建链长。',
    'Immediate neighbor gap is NOT chain length.': '单步邻居间距不等于累计链长。',
}


def chinese(text):
    if text in LABELS:
        return LABELS[text]
    if text in METHOD_LABELS:
        return METHOD_LABELS[text]
    if '\n' in text:
        return '\n'.join(chinese(line) for line in text.split('\n'))
    for experiment in ('R1-E', 'R1'):
        if text.startswith(experiment + ': '):
            return experiment + '：' + chinese(text[len(experiment) + 2:])
        if text.startswith(experiment + ' '):
            return experiment + ' ' + chinese(text[len(experiment) + 1:])
    for suffix, replacement in [(' (unavailable)', '（不可用）'),
                                (' unavailable', '（不可用）'),
                                (' at holdout y', '（同横向剖面）')]:
        if text.endswith(suffix):
            return chinese(text[:-len(suffix)]) + replacement
    for stat in ('median_mae_m', 'p90_mae_m', 'failure_rate_on_valid', 'catastrophic_rate_on_valid'):
        if text.endswith(' ' + stat):
            return chinese(text[:-len(stat) - 1]) + '：' + LABELS[stat]
    return text


def translate_figure(fig):
    """Translate text artists without changing plotted data or axis limits."""
    from matplotlib.text import Text
    for artist in fig.findobj(match=Text):
        artist.set_text(chinese(artist.get_text()))
