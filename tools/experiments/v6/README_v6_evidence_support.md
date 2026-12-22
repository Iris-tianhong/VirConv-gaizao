# V6-P2-A AutoDL 执行手册

只新增 3 个支持度特征：log1p(mean NL)、log1p(mean NV)、mean NV/(mean NL+mean NV)。零分母取 0。
每个 transformation 在 StVD 后、point feature encoder/voxelization 前截取真实/虚拟点，逆变换后在原 P1 initial oriented proposal 内计数，保存逐 transformation 整数。

11D Logistic 与原 8D Logistic 使用相同训练 rows，但各自拟合 scaler。原 P1 threshold 直接冻结复用，不做第二次选择。11D threshold 仅在 seed1024 calibration 选择。

上传新增文件即可：v6_evidence_support.py、export_v6_evidence_support.py、run_v6_p2a.py、test_v6_evidence_support.py，放到 /root/VirConv/tools/experiments/。不要替换已完成 P1 的模型源码、配置和旧脚本。

## 0. 环境和路径变量

以下示例按上一轮 v01 命名。若实际 fit 是 v02，仅把 P1_FIT 改为真实目录。
变量仅影响当前终端。输出目录必须不存在，失败后保留目录并改用 v02。

~~~bash
cd /root/VirConv
conda activate spconv2
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

P1_ROOT=output/20260829_XY条件增益可预测性_v06p1
P2_ROOT=output/20260905_证据数量增量验证_v06p2a
P1_FIT="$P1_ROOT/fit_calibration_seed1024_v01"
P1_SPLIT="$P1_ROOT/split_v01.json"

python -m unittest tools.experiments.test_v6_evidence_support -v

python -m tools.experiments.run_v6_p2a diagnose \
  --p1_fit_dir "$P1_FIT" \
  --held1024 "$P1_ROOT/heldout_seed1024_v01" \
  --held2048 "$P1_ROOT/heldout_seed2048_v01" \
  --output_dir "$P2_ROOT/p1_diagnostics_v01"
~~~

先阅读 diagnostics.json：calibration 是否获益、matched-positive base rate/AUPRC、precision、recall。没有数据不能推断失败机制；calibration 无收益也不能单独证明特征没有信息。

## 1. 先 smoke3，再 smoke32

~~~bash
python -m tools.experiments.export_v6_evidence_support \
  --p1_export_dir "$P1_ROOT/seed1024_val3769_v01" \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --max_samples 3 \
  --output_dir "$P2_ROOT/support_seed1024_smoke3_v01"

python -c "import json,pathlib; p=pathlib.Path('$P2_ROOT/support_seed1024_smoke3_v01'); s=json.load(open(p/'summary.json')); assert s['status']=='complete' and s['scene_count']==3,s; print(s['max_replay_abs'])"

python -m tools.experiments.export_v6_evidence_support \
  --p1_export_dir "$P1_ROOT/seed1024_val3769_v01" \
  --max_samples 32 \
  --output_dir "$P2_ROOT/support_seed1024_smoke32_v01"

python -c "import json,pathlib; p=pathlib.Path('$P2_ROOT/support_seed1024_smoke32_v01'); s=json.load(open(p/'summary.json')); assert s['status']=='complete' and s['scene_count']==32,s; print(s['max_replay_abs'])"
~~~

`max_replay_abs` 严格检查 support sidecar 真正依赖的 stage-0 身份、proposal box 与 proposal score；任意 mismatch 都停止。历史 P1 的 RoI boxes/scores 保持不可变并直接复用，不要求重新推理复现：同一 seed 的独立单帧诊断已经证明，自定义 CUDA RoI 路径会产生明显的跨运行非确定性，而 stage-0 仍在 1e-6 内一致。不要放宽 stage-0 匹配阈值，也不要重新生成不同的 split。支持度脚本读取原配置中的实际数据路径，因此沿用 P1 成功运行的配置即可，无须再次生成 val.txt。

## 2. 两个 seed 完整支持度导出

seed 从对应 P1 NPZ 读取，不另传 --seed。每个 seed 需重放 detector 一次以重现 StVD 输入；保存的预测/标签始终来自旧 P1 NPZ。

~~~bash
python -m tools.experiments.export_v6_evidence_support \
  --p1_export_dir "$P1_ROOT/seed1024_val3769_v01" \
  --output_dir "$P2_ROOT/support_seed1024_val3769_v01"

python -m tools.experiments.export_v6_evidence_support \
  --p1_export_dir "$P1_ROOT/seed2048_val3769_v01" \
  --output_dir "$P2_ROOT/support_seed2048_val3769_v01"

python -c "import json,pathlib; root=pathlib.Path('$P2_ROOT'); a=json.load(open(root/'support_seed1024_val3769_v01/summary.json')); b=json.load(open(root/'support_seed2048_val3769_v01/summary.json')); assert all(s['status']=='complete' and s['scene_count']==3769 and s['scope']=='full_export' for s in (a,b)); assert a['p1_source_hashes']==b['p1_source_hashes']; assert a['support_source_hashes']==b['support_source_hashes']; print('paired support exports valid')"
~~~

如果原 P1 使用不同 --cfg_file / --ckpt 路径，所有 export 命令必须传入原样路径。源文件哈希包括路径键；路径与内容都必须相同。

## 3. 训练 11D Logistic 与冻结 calibration

~~~bash
python -m tools.experiments.run_v6_p2a fit \
  --p1_export_dir "$P1_ROOT/seed1024_val3769_v01" \
  --support_dir "$P2_ROOT/support_seed1024_val3769_v01" \
  --split_file "$P1_SPLIT" \
  --p1_fit_dir "$P1_FIT" \
  --output_dir "$P2_ROOT/fit_seed1024_v01"
~~~

程序先复现原 8D scaler/weights，核对 P1 calibration AP；再对 11D 执行 101 分位数去重及两个端点的阈值搜索。每个阈值实时显示进度，并把 calibration_search.csv 写盘。若 8D refit 不一致，检查软件版本/输入，不应悄悄采用一个新 P1 基线。

## 4. 固定 policy，评估两组 held-out

~~~bash
python -m tools.experiments.run_v6_p2a evaluate \
  --p1_export_dir "$P1_ROOT/seed1024_val3769_v01" \
  --support_dir "$P2_ROOT/support_seed1024_val3769_v01" \
  --split_file "$P1_SPLIT" \
  --policy_file "$P2_ROOT/fit_seed1024_v01/frozen_policy.json" \
  --p1_heldout_dir "$P1_ROOT/heldout_seed1024_v01" \
  --output_dir "$P2_ROOT/heldout_seed1024_v01"

python -m tools.experiments.run_v6_p2a evaluate \
  --p1_export_dir "$P1_ROOT/seed2048_val3769_v01" \
  --support_dir "$P2_ROOT/support_seed2048_val3769_v01" \
  --split_file "$P1_SPLIT" \
  --policy_file "$P2_ROOT/fit_seed1024_v01/frozen_policy.json" \
  --p1_heldout_dir "$P1_ROOT/heldout_seed2048_v01" \
  --output_dir "$P2_ROOT/heldout_seed2048_v01"

python -m tools.experiments.run_v6_p2a summarize \
  --held1024 "$P2_ROOT/heldout_seed1024_v01" \
  --held2048 "$P2_ROOT/heldout_seed2048_v01" \
  --output_dir "$P2_ROOT/cross_seed_v01"
~~~

程序核对历史 P1 的 F/F、XY Oracle、Logistic AP，绝对差必须小于 0.001。P2-A 与 P1 使用完全相同的旧 boxes/scores/labels，只改变路由策略。

## 判定和输出

主要结果为 cross_seed_v01/report.md（检测表、机制表）和 summary.json。
两 seed 都正 AP、recovery >=30%、Hard/BEV delta >=-0.20 为 Strong Go。
两 seed 都正 AP 且安全、至少一个 recovery >=30%、另一个 >=20% 为 Weak Go。
同时独立报告两 seed 的 P2-minus-P1 AP，判断支持度是否真的提供增量。

AP 门槛是预算筛查规则。旧 held-out 已经看过，结果仅作探索性验证；未通过不等于信息论上不可预测。

P1 完整目录与 support.npz 都须保留。支持度文件通过 SHA256 绑定旧 P1 导出。
本地只能验证纯 CPU 逻辑；GPU replay、逆变换后实际点数及 KITTI AP 以 AutoDL smoke/full 输出为准。
