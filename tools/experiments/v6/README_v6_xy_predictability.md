# V6-P1 AutoDL 运行手册

V6-P1 使用固定的 8 维专家分歧/置信特征，训练一个 Logistic Regression，
并以 Dxy 单阈值作为诊断基线。检测器 checkpoint 完全冻结，不包含点数特征。

正式实验必须按本手册顺序执行。两个 full export 之间不要修改代码、配置或
checkpoint；否则 source hash 校验会拒绝 seed2048。

## 1. 环境与输入

~~~bash
cd /root/VirConv
conda activate spconv2

test -f tools/cfgs/models/kitti/VirConv-T.yaml
test -f output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth
test -f data/kitti/ImageSets/val.txt
test "$(wc -l < data/kitti/ImageSets/val.txt)" -eq 3769
echo "V6-P1 inputs present"
~~~

## 2. CPU 检查

~~~bash
python -m unittest \
  tools.experiments.test_v6_quick_oracle \
  tools.experiments.test_ted_head_v6q_source \
  tools.experiments.test_v6_component_soft_oracle \
  tools.experiments.test_v6_xy_predictability -v

python -m py_compile \
  pcdet/models/roi_heads/ted_head.py \
  tools/experiments/v6_xy_predictability.py \
  tools/experiments/v6_xy_route_eval.py \
  tools/experiments/make_v6_xy_split.py \
  tools/experiments/export_v6_xy_predictability.py \
  tools/experiments/fit_v6_xy_predictability.py \
  tools/experiments/evaluate_v6_xy_predictability.py \
  tools/experiments/summarize_v6_xy_predictability.py
~~~

## 3. 创建唯一 split

只执行一次：

~~~bash
python -m tools.experiments.make_v6_xy_split \
  --val_file data/kitti/ImageSets/val.txt \
  --output_file output/20260829_XY条件增益可预测性_v06p1/split_v01.json

python -c "import json; p='output/20260829_XY条件增益可预测性_v06p1/split_v01.json'; s=json.load(open(p)); assert len(s['explore_train'])==2261; assert len(s['calibration'])==754; assert len(s['held_out'])==754; assert len(set(s['explore_train']+s['calibration']+s['held_out']))==3769; print(s['sha256'])"
~~~

如果文件已存在，脚本会拒绝覆盖。后续两个 seed 必须引用同一个文件。

## 4. 两个 seed 的 smoke3

~~~bash
python -m tools.experiments.export_v6_xy_predictability \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --seed 1024 \
  --split_file output/20260829_XY条件增益可预测性_v06p1/split_v01.json \
  --batch_size 1 \
  --workers 0 \
  --max_samples 3 \
  --output_dir output/20260829_XY条件增益可预测性_v06p1/seed1024_smoke3_v01

python -m tools.experiments.export_v6_xy_predictability \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --seed 2048 \
  --split_file output/20260829_XY条件增益可预测性_v06p1/split_v01.json \
  --batch_size 1 \
  --workers 0 \
  --max_samples 3 \
  --output_dir output/20260829_XY条件增益可预测性_v06p1/seed2048_smoke3_v01
~~~

~~~bash
python -c "import json,pathlib; root=pathlib.Path('output/20260829_XY条件增益可预测性_v06p1'); rows=[json.load(open(root/x/'summary.json')) for x in ('seed1024_smoke3_v01','seed2048_smoke3_v01')]; assert [r['seed'] for r in rows]==[1024,2048],rows; assert all(r['status']=='complete' and r['scene_count']==3 and r['scientific_scope']=='smoke_only' for r in rows),rows; assert all(r['original_annotation_count']==3 and r['feature_names']==['dx','dy','dxy','delta_radial','delta_tangential','distance','fusion_score','proposal_score'] for r in rows),rows; print('V6-P1 smoke3 passed')"
~~~

## 5. Seed 1024 full export

~~~bash
python -m tools.experiments.export_v6_xy_predictability \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --seed 1024 \
  --split_file output/20260829_XY条件增益可预测性_v06p1/split_v01.json \
  --batch_size 1 \
  --workers 0 \
  --output_dir output/20260829_XY条件增益可预测性_v06p1/seed1024_val3769_v01

python -c "import json,pathlib; p=pathlib.Path('output/20260829_XY条件增益可预测性_v06p1/seed1024_val3769_v01'); s=json.load(open(p/'summary.json')); h=json.load(open(p/'source_hashes.json')); assert s['status']=='complete' and s['seed']==1024 and s['scene_count']==3769,s; assert s['scientific_scope']=='full_export' and s['original_annotation_count']==3769,s; assert h['before']==h['after'],h; print('seed1024 full export passed')"
~~~

## 6. Seed 2048 full export

保持代码、配置和 checkpoint 不变：

~~~bash
python -m tools.experiments.export_v6_xy_predictability \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --seed 2048 \
  --split_file output/20260829_XY条件增益可预测性_v06p1/split_v01.json \
  --batch_size 1 \
  --workers 0 \
  --output_dir output/20260829_XY条件增益可预测性_v06p1/seed2048_val3769_v01

python -c "import json,pathlib; root=pathlib.Path('output/20260829_XY条件增益可预测性_v06p1'); p=root/'seed2048_val3769_v01'; s=json.load(open(p/'summary.json')); h1=json.load(open(root/'seed1024_val3769_v01'/'source_hashes.json')); h2=json.load(open(p/'source_hashes.json')); assert s['status']=='complete' and s['seed']==2048 and s['scene_count']==3769,s; assert h2['before']==h2['after']==h1['before']==h1['after']; print('seed2048 full export and cross-seed hashes passed')"
~~~

## 7. 只用 seed1024 训练与校准

该步骤会在 754 个 calibration frames 上运行约 300 次离线 KITTI evaluator，
不再执行神经网络前向。

~~~bash
python -m tools.experiments.fit_v6_xy_predictability \
  --export_dir output/20260829_XY条件增益可预测性_v06p1/seed1024_val3769_v01 \
  --split_file output/20260829_XY条件增益可预测性_v06p1/split_v01.json \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --output_dir output/20260829_XY条件增益可预测性_v06p1/fit_calibration_seed1024_v01
  
  1

python -c "import json,pathlib; p=pathlib.Path('output/20260829_XY条件增益可预测性_v06p1/fit_calibration_seed1024_v01'); s=json.load(open(p/'summary.json')); q=json.load(open(p/'frozen_policy.json')); assert s['status']=='complete' and q['status']=='frozen' and q['trained_seed']==1024; assert max(s['offline_f_f_equivalence_abs'].values())<0.001,s; print(json.dumps({'dxy':s['dxy_best'],'logistic':s['logistic_best']},indent=2)); print('V6-P1 policy frozen')"
~~~

## 8. 两个 seed 的 held-out probe

两个命令使用同一个 seed1024 frozen policy。禁止对 seed2048 重新训练或选阈值。

~~~bash
python -m tools.experiments.evaluate_v6_xy_predictability \
  --export_dir output/20260829_XY条件增益可预测性_v06p1/seed1024_val3769_v01 \
  --policy_file output/20260829_XY条件增益可预测性_v06p1/fit_calibration_seed1024_v01/frozen_policy.json \
  --split_file output/20260829_XY条件增益可预测性_v06p1/split_v01.json \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --output_dir output/20260829_XY条件增益可预测性_v06p1/heldout_seed1024_v01

python -m tools.experiments.evaluate_v6_xy_predictability \
  --export_dir output/20260829_XY条件增益可预测性_v06p1/seed2048_val3769_v01 \
  --policy_file output/20260829_XY条件增益可预测性_v06p1/fit_calibration_seed1024_v01/frozen_policy.json \
  --split_file output/20260829_XY条件增益可预测性_v06p1/split_v01.json \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --output_dir output/20260829_XY条件增益可预测性_v06p1/heldout_seed2048_v01
~~~

~~~bash
python -c "import json,pathlib; root=pathlib.Path('output/20260829_XY条件增益可预测性_v06p1'); rows=[json.load(open(root/x/'summary.json')) for x in ('heldout_seed1024_v01','heldout_seed2048_v01')]; assert [r['seed'] for r in rows]==[1024,2048],rows; assert all(r['status']=='complete' and r['scene_count']==754 for r in rows),rows; assert all(max(r['offline_f_f_equivalence_abs'].values())<0.001 for r in rows),rows; print(json.dumps([{'seed':r['seed'],'dxy':r['dxy'],'logistic':r['logistic']} for r in rows],indent=2))"
~~~

## 9. 冻结决策汇总

~~~bash
python -m tools.experiments.summarize_v6_xy_predictability \
  --seed1024_summary output/20260829_XY条件增益可预测性_v06p1/heldout_seed1024_v01/summary.json \
  --seed2048_summary output/20260829_XY条件增益可预测性_v06p1/heldout_seed2048_v01/summary.json \
  --output_dir output/20260829_XY条件增益可预测性_v06p1/cross_seed_v01

python -c "import json,pathlib; p=pathlib.Path('output/20260829_XY条件增益可预测性_v06p1/cross_seed_v01'); s=json.load(open(p/'summary.json')); assert s['status']=='complete' and len(s['seeds'])==2,s; print(json.dumps(s['decision'],indent=2)); print((p/'report.md').read_text())"
~~~

## 10. 失败处理与主要产物

任何断言失败都停止，不进入下一步。失败目录保留，不覆盖；修复后使用 v02、
v03。若源代码在两次 full export 之间发生变化，两个 seed 都必须用同一新版本
重新导出。

主要产物：

~~~text
split_v01.json
seed1024_val3769_v01/proposals.npz
seed1024_val3769_v01/original_annotations.pkl
seed2048_val3769_v01/proposals.npz
seed2048_val3769_v01/original_annotations.pkl
fit_calibration_seed1024_v01/frozen_policy.json
fit_calibration_seed1024_v01/calibration_search.csv
heldout_seed1024_v01/summary.json
heldout_seed2048_v01/summary.json
cross_seed_v01/summary.json
cross_seed_v01/report.md
~~~
