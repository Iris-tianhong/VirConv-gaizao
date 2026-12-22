# 服务器离线诊断命令

先将本地以下两个文件同步到服务器 VirConv 项目中的相同相对路径：

- `tools/experiments/v11/diagnose_saved_kitti.py`（诊断入口）
- `tools/experiments/v11/diagnose_p3a_bev_3d_gap.py`（框转换、旋转 IoU 与帧校验函数）

代码与本说明统一放在 `tools/experiments/v11`，结果统一放在 `output/v11`。其中已有的 `overall_metrics.csv`、`epoch_metrics.csv`、`diagnosis_report.md` 为本地日志核对结果；服务器每次运行写入独立子目录。

在已有 VirConv 环境中运行。下方项目路径和 KITTI 路径来自历史日志，按服务器实际位置修改；不会启动训练或模型推理。预测路径同样要求在服务器存在。

```bash
conda activate virconv  # 换成已有 VirConv 环境名称；已激活则跳过
cd /root/VirConv
KITTI_ROOT=/mnt3/litianhong/kitti
RESULT_ROOT=output/cfgs/models/kitti
RUN_DIR=output/v11/saved_$(date +%Y%m%d_%H%M%S)

python tools/experiments/v11/diagnose_saved_kitti.py \
  --kitti-root "$KITTI_ROOT" \
  --result "T60=$RESULT_ROOT/VirConv-T/default/eval/eval_with_train/epoch_60/val/result.pkl" \
  --result "T_SE_SA60=$RESULT_ROOT/VirConv-T-SE-SA/default/eval/eval_with_train/epoch_60/val/result.pkl" \
  --count-real-points \
  --output-dir "$RUN_DIR"
```

要求 `KITTI_ROOT` 包含 `kitti_infos_val.pkl`、`training/calib/*.txt` 和原始 `training/velodyne/*.bin`（四列 float32）。GT 从 infos 读取，无须另读 label_2。帧数与顺序不符会报错。

如需同时按当前仓库官方 KITTI 评估程序重算 AP，在上述命令末尾加 `--official-ap`。该选项需要原有 VirConv/PyTorch/CUDA/Numba 评估环境；失败时已完成的误差 CSV 仍然保留，但不能视为 AP 核对完成。重新运行请使用新的输出目录。

如只想先算定位误差和距离分组，可删除 `--count-real-points`，此时不读原始点云，也不生成 point_support.csv。

输出：

- `overall_metrics.csv`：最终框覆盖率、匹配数量和误差统计；AP 独立保存在可选的 `official_ap_*.txt`。
- `distance_error.csv`：0–20、20–30、30–40、40–50、50 米以上。
- `point_support.csv`：原始真实雷达点数 0、1–4、5–9、10–19、20 及以上。
- `per_gt.csv`：逐 GT 的匹配结果、最佳 IoU、点数和各项误差。
- `unmatched_predictions.csv`：未分配给合格 Car GT 的预测，不能直接称为官方假阳性。
- `metadata.json`、`diagnosis_report.md`：统计口径及边界。

统计口径：仅分析 difficulty 为 0/1/2 的 Car；距离为 LiDAR 坐标系中 GT 三维中心的欧氏距离；真实点数直接从原始雷达文件重算。3D IoU≥0.3 与 ≥0.7 各自独立进行最大总 IoU 一对一匹配，误差仅对匹配目标统计。深度误差使用相机坐标系 GT/预测三维中心的 Z 差，单位为米。

coverage_recall 是每个 GT 是否被任一最终预测覆盖的几何召回率，既非一对一匹配成功率，也非官方 KITTI 难度分组 Recall。组外目标不参与分组 AP，因为脚本不计算分组 AP。所有坐标转换复用当前仓库实现。比较模型时同时检查样本数量和未匹配率，避免匹配样本变化造成误读。

脚本不统计虚拟点数量，不执行虚拟点删点或重推理，也不导出初始候选框。暂不据此给出虚拟点因果结论。

本地已验证匹配、IoU、真实点计数和合成数据完整输出流程；完整真实数据诊断与官方 AP 需在服务器环境执行。
