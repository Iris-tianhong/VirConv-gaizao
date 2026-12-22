# V6-CS AutoDL 运行手册

V6-CS 每个 seed 只运行一次模型，同时产生 Original、F/F、F/P、四个
Component Oracle、Whole Hard 和 Whole Soft。所有变体固定使用 Fusion score。

## 1. 环境与输入

~~~bash
cd /root/VirConv
conda activate spconv2

test -f tools/cfgs/models/kitti/VirConv-T.yaml
test -f output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth
test -f data/kitti/ImageSets/val.txt
test "$(wc -l < data/kitti/ImageSets/val.txt)" -eq 3769
echo "V6-CS inputs present"
~~~

## 2. CPU 检查

~~~bash
python -m unittest \
  tools.experiments.test_v6_quick_oracle \
  tools.experiments.test_ted_head_v6q_source \
  tools.experiments.test_v6_component_soft_oracle -v

python -m py_compile \
  pcdet/models/roi_heads/ted_head.py \
  tools/experiments/v6_quick_oracle.py \
  tools/experiments/run_v6_quick_oracle.py \
  tools/experiments/v6_component_soft_oracle.py \
  tools/experiments/run_v6_component_soft_oracle.py \
  tools/experiments/summarize_v6_component_soft.py
~~~

测试显示 OK 且 py_compile 退出码为 0 后再进入 GPU smoke。

## 3. Seed 1024 smoke3

~~~bash
python -m tools.experiments.run_v6_component_soft_oracle \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --seed 1024 \
  --batch_size 1 \
  --workers 0 \
  --max_samples 3 \
  --output_dir output/20260829_组件与软路由上限验证_v06cs/seed1024_smoke3_v01
~~~

~~~bash
python -c "import json,pathlib; p=pathlib.Path('output/20260829_组件与软路由上限验证_v06cs/seed1024_smoke3_v01'); s=json.load(open(p/'summary.json')); assert s['status']=='complete',s; assert s['scene_count']==3,s; assert s['equivalence']['status']=='passed',s; assert len(s['detection_rows'])==9,s; assert all(r['n_down_0_7']==0 for r in s['proposal_rows']),s; assert all(r['n_down_0_7']==0 for r in s['gt_sanity_rows']),s; assert s['soft_alpha_all']['count']==s['proposal_all']['whole_soft']['count'],s; assert s['decision']['outcome']=='smoke_only_no_scientific_decision',s; print('V6-CS seed1024 smoke3 passed')"
~~~

## 4. Seed 1024 smoke32

~~~bash
python -m tools.experiments.run_v6_component_soft_oracle \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --seed 1024 \
  --batch_size 1 \
  --workers 0 \
  --max_samples 32 \
  --output_dir output/20260829_组件与软路由上限验证_v06cs/seed1024_smoke32_v01
~~~

~~~bash
python -c "import json,pathlib; p=pathlib.Path('output/20260829_组件与软路由上限验证_v06cs/seed1024_smoke32_v01'); s=json.load(open(p/'summary.json')); assert s['status']=='complete',s; assert s['scene_count']==32,s; assert max(s['equivalence']['ap_absolute_differences'].values())<0.001,s; assert all(r['n_down_0_7']==0 for r in s['proposal_rows']),s; assert all(r['n_down_0_7']==0 for r in s['gt_sanity_rows']),s; print(json.dumps(s['detection_rows'],ensure_ascii=False,indent=2)); print(json.dumps(s['proposal_all'],ensure_ascii=False,indent=2)); print(json.dumps(s['soft_alpha_all'],ensure_ascii=False,indent=2)); print('V6-CS seed1024 smoke32 passed')"
~~~

## 5. Seed 1024 val 3769

~~~bash
python -m tools.experiments.run_v6_component_soft_oracle \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --seed 1024 \
  --batch_size 1 \
  --workers 0 \
  --output_dir output/20260829_组件与软路由上限验证_v06cs/seed1024_val3769_v01
~~~

~~~bash
python -c "import json,pathlib; p=pathlib.Path('output/20260829_组件与软路由上限验证_v06cs/seed1024_val3769_v01'); s=json.load(open(p/'summary.json')); assert s['status']=='complete',s; assert s['scene_count']==3769,s; assert s['seed']==1024,s; assert s['decision']['outcome']=='single_seed_candidate_only',s; assert max(s['equivalence']['ap_absolute_differences'].values())<0.001,s; assert all(r['n_down_0_7']==0 for r in s['proposal_rows']),s; print('V6-CS seed1024 val3769 valid')"
~~~

## 6. Seed 2048 smoke3

~~~bash
python -m tools.experiments.run_v6_component_soft_oracle \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --seed 2048 \
  --batch_size 1 \
  --workers 0 \
  --max_samples 3 \
  --output_dir output/20260829_组件与软路由上限验证_v06cs/seed2048_smoke3_v01
~~~

~~~bash
python -c "import json,pathlib; p=pathlib.Path('output/20260829_组件与软路由上限验证_v06cs/seed2048_smoke3_v01'); s=json.load(open(p/'summary.json')); assert s['status']=='complete',s; assert s['scene_count']==3,s; assert s['seed']==2048,s; assert s['equivalence']['status']=='passed',s; assert all(r['n_down_0_7']==0 for r in s['proposal_rows']),s; print('V6-CS seed2048 smoke3 passed')"
~~~

## 7. Seed 2048 val 3769

保持代码、配置和 checkpoint 与 seed1024 正式运行完全相同。

~~~bash
python -m tools.experiments.run_v6_component_soft_oracle \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --seed 2048 \
  --batch_size 1 \
  --workers 0 \
  --output_dir output/20260829_组件与软路由上限验证_v06cs/seed2048_val3769_v01
~~~

~~~bash
python -c "import json,pathlib; p=pathlib.Path('output/20260829_组件与软路由上限验证_v06cs/seed2048_val3769_v01'); s=json.load(open(p/'summary.json')); assert s['status']=='complete',s; assert s['scene_count']==3769,s; assert s['seed']==2048,s; assert s['decision']['outcome']=='single_seed_candidate_only',s; assert max(s['equivalence']['ap_absolute_differences'].values())<0.001,s; assert all(r['n_down_0_7']==0 for r in s['proposal_rows']),s; print('V6-CS seed2048 val3769 valid')"
~~~

## 8. 跨 seed 汇总

两个正式 val 都通过后执行：

~~~bash
python -m tools.experiments.summarize_v6_component_soft \
  --seed1024_dir output/20260829_组件与软路由上限验证_v06cs/seed1024_val3769_v01 \
  --seed2048_dir output/20260829_组件与软路由上限验证_v06cs/seed2048_val3769_v01 \
  --output_dir output/20260829_组件与软路由上限验证_v06cs/cross_seed_v01
~~~

~~~bash
python -c "import json,pathlib; p=pathlib.Path('output/20260829_组件与软路由上限验证_v06cs/cross_seed_v01'); s=json.load(open(p/'cross_seed_summary.json')); assert s['status']=='complete',s; assert s['seeds']==[1024,2048],s; print(json.dumps(s['decision'],ensure_ascii=False,indent=2)); print('V6-CS cross-seed summary valid')"

sed -n '1,260p' output/20260829_组件与软路由上限验证_v06cs/cross_seed_v01/report.md
~~~

## 9. 主要输出

每个 seed 目录包含：

~~~text
summary.json
report.md
detection_results.csv
proposal_diagnostics.csv
gt_sanity.csv
soft_alpha.csv
matching_summary.json
frame_diagnostics.jsonl
source_hashes.json
run.log
original/result.pkl
f_f/result.pkl
f_p/result.pkl
xy/result.pkl
vertical/result.pkl
lw/result.pkl
yaw/result.pkl
whole_hard/result.pkl
whole_soft/result.pkl
~~~

Smoke 结果只检查实现。方法结论只读取两个 3769 帧结果及
cross_seed_v01/cross_seed_summary.json。

失败目录必须保留，不覆盖；修复后使用 v02、v03 等新目录。
