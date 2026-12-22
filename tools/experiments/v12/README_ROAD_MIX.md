# 道路范围引导的混合采样

策略名 `density_road_mix`。使用原 VirConv-T.yaml 和原 Nx8 点云，不切换到语义点云模型配置，语义不作为网络输入特征。

## 规则

1. 离线将 Patchwork++ 的 ground_idx 对应的原始 velodyne 真实地面点投影到图像，读取原分辨率 H×W×19 semantic_probabilities 的第 0 类道路概率。
2. 在 LiDAR XY 建立 0.5 米 BEV 网格，范围 x=[0,80)、y=[-80,80)。每格至少 2 个真实地面点，道路概率中位数至少 0.7、无概率不高于 0.3 的反证、高度极差不超过 0.3 米，才视为可靠道路。地面高度取中位数。
3. 仅补两侧都有道路支持且高度差不超过 0.2 米的单格空洞；大空洞、遮挡区、未知区域不强行当道路。
4. 虚拟点落在可靠道路格、距地面高度大于 0.2 米且小于 3 米，按密度选；道路表面和其他区域随机选。训练时逆映射全局旋转、翻转、缩放和场景交换后查网格；高度阈值在当前增强尺度下应用。
5. 恢复 density_far50 的每 6 米箱预算（10 箱，末箱含更远点，x>=48 米最多保留 50%），不是固定 20/40/60。每箱按两类候选点数比例分配保留配额：道路区 floor(q*n_road/n)，其余 q-q_road。总配额不变。

局部物体增强后按照物体新位置查询道路；道路不跟随单个物体移动。未知区域回退随机，不能保证被车辆遮挡的道路都能恢复。没有使用 GT 构建道路。

**因为分割图给出的是“哪些图像像素属于道路”，而我们需要的是“道路在三维空间中覆盖哪些位置”。Patchwork++ 地面点提供可信的三维位置，分割图提供道路语义。**

比如，一个像素的道路概率为 0.95，只能说明这条相机射线上看到了道路；它位于前方 10 米还是 40 米，还需要深度或地面几何才能确定。

将真实地面点投影到图像，就是给已知三维位置读取道路语义：

\[ \mathbf p_i=(x_i,y_i,z_i) \ \xrightarrow{\text{标定投影}}\  (u_i,v_i) \ \xrightarrow{\text{查询分割图}}\  P_{\mathrm{road}}(u_i,v_i) \]

这样得到的是：**位于三维位置 \(\mathbf p_i\) 的真实地面点，有多大概率属于道路。**这一步不需要重新分割图像。

具体可以这样构建道路范围：

1. **取得真实地面点**
   根据 Patchwork++ 的索引，从原始 LiDAR 点云取出地面点。
2. **给地面点附加道路概率**
   使用标定投影到分割概率图，过滤相机后方、视野外点。投影读取还要注意遮挡和相机/LiDAR 视角差异，不能把每次查询都视作可靠对应。
3. **建立 BEV 道路网格**
   将地面点按 \(x,y\) 放入网格，例如每格 0.5 米，统计道路概率、支持点数量和地面高度。将网格区分为：
   - 有可靠道路支持；
   - 有可靠非道路支持；
   - 没有足够证据，属于未知。
4. **有限补全缺口**
   仅对附近有道路支持的小缺口进行补全，保留明确的非道路边界。车辆遮挡下方可能没有可见道路，不能直接判为非道路；但也不能无限扩张道路区域。较大或证据不足的缺口仍按未知处理。
5. **形成密度采样空间**
   对虚拟点，根据它的 XY 所在道路网格及局部地面高度判断：

\[ \text{使用密度采样} = \text{位于可靠道路范围} \land 0.2<h_{\text{离地}}<3.0\ \text{米} \]

其他点使用随机采样。这里的高度范围是待验证的实验参数。

**为什么不直接用虚拟点已有的道路概率？**
因为车身像素通常属于“车辆”，道路概率低。若直接按虚拟点道路概率分流，真正的车体点反而会被分到随机区域。我们需要先确定车下面的**道路占地范围**，再将这个范围向上延伸，覆盖车体空间。

**Patchwork++ 也不是唯一的三维转换办法。**还可以让道路像素的相机射线与估计地面相交，得到更密集的道路位置。它更适合补充网格，但远处接近地平线时对地面误差很敏感。因此，我建议先用真实地面点建立可靠道路支持，再谨慎补全，而不是直接用存在深度误差的虚拟点确定全部道路边界。

## 离线构建

在持有完整概率图的服务器执行（修改实际路径）：

```bash
python -m tools.experiments.v12.build_road_grids \
  --training-root /mnt1/litianhong/kitti/training \
  --probabilities /mnt1/litianhong/kitti/training/semantic_probabilities \
  --ground-dir /mnt1/litianhong/kitti/training/ground_patchworkpp \
  --output /mnt1/litianhong/kitti/training/road_bev_v1
```

默认处理全部概率图；可用 --frame-ids 指定帧列表。训练和验证涉及的每帧都需要网格。现有输出不覆盖，请使用新目录。每帧输出 npz 与总体 manifest.json；检查输出道路格数，零格会全帧回退随机。

## 训练及缓存

在原训练命令中替换采样选项并添加：

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.train_kitti_mini2 \
  --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
  --data-root /mnt/sdb1/jiangjiazheng/kitti \
  --subset-dir /mnt/sdb1/jiangjiazheng/kitti_mini_1200_seed1024 \
  --output-dir /mnt/sdb1/jiangjiazheng/virconv_outputs/run_6 \
  --seed 666 \
  --virtual-sampling density_road_mix \
  --density-radius 0.6 \
  --lr-schedule original \
  --road-grid-dir /mnt/sdb1/jiangjiazheng/kitti/training/road_bev_v1 \
  --density-cache-dir /mnt/sdb1/jiangjiazheng/virconv_cache/v12_density

```

新实验使用新 output-dir，学习率参数保持对照实验一致。不同机器需要先复制 road_bev_v1。网格是离线道路缓存，训练/验证只读，不在线拟合道路。验证密度分数可复用完全匹配的原有缓存；训练增强后的密度仍在线计算。已有地面掩码缓存不参与新方案。

## 导出和查看

同步 tools/export_viewer_predictions.py 和可视化目录的 stvd_tracker.py 至服务器。原导出命令可使用新实验目录，必要时传 --road-grid-dir 覆盖保存的路径。必须保留 --capture-input-traces，重新导出，旧 traces 不会自动更新。

本地只传一次 --density_predictions，指向新结果，例如：

```powershell
.\.venv\Scripts\python.exe main.py --bundle_root demo\frames --frame_id 000008 --model density --mode stvd --baseline_predictions demo\paired_predictions\baseline2 --density_predictions demo\paired_predictions\road_mix
```

已有绿色保留、红色删除和蓝色真实点显示继续使用。新增记录 road_density_region，界面显示道路上方密度区域和其余随机区域的候选/保留数。数字是当前 trace 全部点统计，不是当前局部视角内计数。

## 验证范围

本地测试覆盖预算、密度区排序、全局增强和场景交换逆映射、单格补洞及负证据。未在本地执行 CUDA 训练/AP，也没有本地完整概率图进行真实全数据构建。先导出若干帧检查道路区域覆盖率，再进行训练。
