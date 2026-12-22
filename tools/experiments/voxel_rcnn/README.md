# KITTI Car 原版 Voxel R-CNN 验证

从 VirConv 根目录使用原有 Linux CUDA 环境。只同步本目录和 `pretrained/voxel_rcnn_car_84.54.pth`。不替换共享代码，不安装第二套 pcdet，不使用深度虚拟点、生成模块、TTA 或 WBF。本次入口只做验证，不训练。

## 运行

下面使用 GPU 0，实际 batch size 为 1。需要 `ImageSets/val.txt`、`kitti_infos_val.pkl`（带完整标注和图像尺寸）、`training/velodyne` 和 `training/calib`。无需训练数据库和 planes。每次运行建立新目录，短检查失败时不会启动全量推理。

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/mnt1/litianhong/kitti
OUT=/mnt1/litianhong/virconv_outputs/voxel_rcnn_car_$(date +%Y%m%d_%H%M%S)
echo "$OUT"
(
  set -eo pipefail
  mkdir -p "$OUT"
  python -B -m unittest tools.experiments.voxel_rcnn.test_baseline -v
  python -B -u -m tools.experiments.voxel_rcnn.evaluate --data-root "$DATA" --out "$OUT/smoke" --max-frames 16 2>&1 | tee "$OUT/smoke.log"
  python -B -u -m tools.experiments.voxel_rcnn.evaluate --data-root "$DATA" --out "$OUT/val" 2>&1 | tee "$OUT/val.log"
  cat "$OUT/val/summary.json"
)
```

- 运行时先对比本地下载文件的 SHA256，再读取 model_state，检查 257 个状态项、12 个稀疏卷积核、键名、类型、形状和数值。依据首层判断目标布局，所有 5 维核统一转换，最后使用 strict=True。文件哈希用于核对两端一致性，官方没有在模型表中公布签名。
- 首帧应出现 `Strict load OK`、`anchor logits=(1, 200, 176, 2)` 和 `rois=(1, 100, 7)`。短检查要求检测框总数大于零，只报告 smoke_ok，不计算 AP。
- 全量验证单独跑 3769 帧。每 100 帧打印进度。先写 val/predictions.pkl，再写 val/metrics.txt 和 val/summary.json。只有 status 为 complete 时才算完成评测。以 car_3d_iou_070 下的 R11.moderate 与官方 84.54 比较，delta_moderate_R11_pp 为实测值减去参考值，R40 单独报告。complete 只表示流程完成，不能证明指标相同。
- 一阶段使用完整 anchor，二阶段从 x_conv2/3/4 池化，原版分数阈值为 0.3，最终 NMS 阈值为 0.1。直接投影预测框，不执行 VirConv 对短框的高度调整。GT 只供评测使用。

如果全量预测已保存，评测环节中断，在原终端用相同的 DATA、OUT 重算。新终端请将 OUT 设为上次打印的父目录，不要重新生成时间戳。只读取自己生成且可信的预测文件。

```bash
python -B -u -m tools.experiments.voxel_rcnn.evaluate --data-root "$DATA" --out "$OUT/val" --eval-only
```

## 来源与修改

[OpenPCDet 模型库](https://github.com/open-mmlab/OpenPCDet#kitti-3d-object-detection-baselines) 的 [Voxel R-CNN (Car) 权重](https://drive.google.com/file/d/19_jiAeGLz7V0wNjSJw4cKmMjdm5EW5By/view?usp=sharing)。本地文件 SHA256 为 `e384e1c1f694054fded332d6a98dc99c7abd3a83be6269d110364bc2f42cb946`。

以下文件来自 [OpenPCDet master](https://github.com/open-mmlab/OpenPCDet)，保留随附 Apache-2.0 LICENSE。

- pcdet/models/dense_heads/anchor_head_single.py 使用 VirConv 的 BEV 字段和完整 anchors_root。
- pcdet/models/roi_heads 下的 voxelrcnn_head.py、roi_head_template.py 和 target_assigner/proposal_target_layer.py 适配导入路径及体素索引函数，构造时保留原始 MLP 配置。
- tools/cfgs/kitti_models/voxel_rcnn_car.yaml 改用同目录下的 tools/cfgs/dataset_configs/kitti_dataset.yaml 副本，并显式关闭 VirConv 默认的 WBF。

model.py 直接构建独立的骨干和两阶段检测头。共享模块和标定、体素化、点云算子及评测仍来自当前 VirConv 工程。不向注册表添加模型。
