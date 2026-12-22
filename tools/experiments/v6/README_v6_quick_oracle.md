# V6-Quick Oracle：AutoDL 运行说明

V6-Q 只评估：

```text
Original VirConv-T
V6 F/F
F score + P box
Whole-box GT Oracle
```

不使用 P score，不实现 PI、Component Oracle、Soft Oracle 或 gate。

## 1. 进入环境

以下命令假设仓库位于 `/root/VirConv`，环境名为 `spconv2`。如果服务器路径不同，只替换第一条 `cd`。

```bash
cd /root/VirConv
conda activate spconv2
```

确认配置、checkpoint 和数据存在：

```bash
test -f tools/cfgs/models/kitti/VirConv-T.yaml
test -f output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth
test -f data/kitti/ImageSets/val.txt
test "$(wc -l < data/kitti/ImageSets/val.txt)" -eq 3769
echo "V6-Q inputs present"
```

## 2. CPU 逻辑与语法检查

```bash
python -m unittest \
  tools.experiments.test_v6_quick_oracle \
  tools.experiments.test_ted_head_v6q_source -v
```

```bash
python -m py_compile \
  pcdet/models/roi_heads/ted_head.py \
  tools/experiments/v6_quick_oracle.py \
  tools/experiments/run_v6_quick_oracle.py
```

只有看到所有测试 `OK` 且 `py_compile` 无输出、退出码为 0，才进入 GPU smoke。

## 3. 三帧 GPU smoke

输出目录必须是新目录。如果同名目录已经存在，请把末尾改为 `_v02`，不要覆盖旧结果。

```bash
python -m tools.experiments.run_v6_quick_oracle \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --seed 1024 \
  --batch_size 1 \
  --workers 0 \
  --max_samples 3 \
  --output_dir output/20260829_条件增益路由快速上限验证_v06q/smoke3_seed1024
```

检查：

```bash
python -c "import json,pathlib; p=pathlib.Path('output/20260829_条件增益路由快速上限验证_v06q/smoke3_seed1024'); s=json.load(open(p/'summary.json')); assert s['status']=='complete',s; assert s['scene_count']==3,s; assert s['equivalence']['status']=='passed',s; assert all(r['n_down_0_7']==0 for r in s['mechanism_rows']); assert s['decision']['outcome']=='smoke_only_no_scientific_decision'; print(json.dumps(s,ensure_ascii=False,indent=2)); print('V6-Q smoke3 passed')"
```

三帧结果只检查实现，不解释 AP 或 Go/No-Go。

## 4. 32 帧等价性 smoke

如果此前运行因空 GT 帧触发 CUDA zero-grid，或因点云范围过滤触发 GT metadata count
不一致，请先同步最新版 `run_v6_quick_oracle.py`，并使用新的 `_v03` 目录；旧失败目录保留用于审计。

```bash
python -m tools.experiments.run_v6_quick_oracle \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --seed 1024 \
  --batch_size 1 \
  --workers 0 \
  --max_samples 32 \
  --output_dir output/20260829_条件增益路由快速上限验证_v06q/smoke32_seed1024_v03
```

检查：

```bash
python -c "import json,pathlib; p=pathlib.Path('output/20260829_条件增益路由快速上限验证_v06q/smoke32_seed1024_v03'); s=json.load(open(p/'summary.json')); assert s['status']=='complete',s; assert s['scene_count']==32,s; assert s['equivalence']['status']=='passed',s; assert max(s['equivalence']['ap_absolute_differences'].values())<0.001,s; assert all(r['n_down_0_7']==0 for r in s['mechanism_rows']); print(json.dumps(s,ensure_ascii=False,indent=2)); print('V6-Q smoke32 passed')"
```

32 帧仍不做最终方向判断。

## 5. KITTI val 3769 帧正式筛查

只有 smoke3 和 smoke32 均通过后执行：

```bash
python -m tools.experiments.run_v6_quick_oracle \
  --cfg_file tools/cfgs/models/kitti/VirConv-T.yaml \
  --ckpt output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth \
  --seed 1024 \
  --batch_size 1 \
  --workers 0 \
  --output_dir output/20260829_条件增益路由快速上限验证_v06q/val3769_seed1024
```

正式结果检查：

```bash
python -c "import json,pathlib; p=pathlib.Path('output/20260829_条件增益路由快速上限验证_v06q/val3769_seed1024'); s=json.load(open(p/'summary.json')); assert s['status']=='complete',s; assert s['scene_count']==3769,s; assert s['equivalence']['status']=='passed',s; assert max(s['equivalence']['ap_absolute_differences'].values())<0.001,s; assert all(r['n_down_0_7']==0 for r in s['mechanism_rows']); print(json.dumps(s['matching'],ensure_ascii=False,indent=2)); print(json.dumps(s['detection_rows'],ensure_ascii=False,indent=2)); print(json.dumps(s['mechanism_rows'],ensure_ascii=False,indent=2)); print(json.dumps(s['decision'],ensure_ascii=False,indent=2)); print('V6-Q val3769 valid')"
```

便于查看的最终报告：

```bash
sed -n '1,240p' output/20260829_条件增益路由快速上限验证_v06q/val3769_seed1024/report.md
```

## 6. 输出文件

每个运行目录包含：

```text
arguments.json
source_hashes.json
matching_summary.json
frame_diagnostics.jsonl
summary.json
detection_results.csv
mechanism_diagnostics.csv
report.md
run.log
original/result.pkl
f_f/result.pkl
f_p/result.pkl
oracle/result.pkl
```

科学判断只读取完整 val 的：

```text
summary.json -> decision
report.md
```

冻结判据：

```text
delta AP Oracle < 0.20 AND delta IoU Oracle < 0.01 -> No-Go
0.20 <= delta AP Oracle < 0.50                   -> Weak Go
delta AP Oracle >= 0.50                          -> Strong Go
只有 IoU 过线、AP 未过线                         -> 第二个固定 seed 复查
```

## 7. 失败时先看哪里

```bash
tail -n 120 RUN_DIRECTORY/run.log
cat RUN_DIRECTORY/summary.json
```

`summary.json` 的 `status` 不是 `complete` 时，该运行无效，不解释 Oracle 数字。不要在失败目录上覆盖重跑；使用新的版本化输出目录。



# V6-Quick Oracle

> Candidate-only inference screen. This is not a trained-model improvement claim.

## Validity

- F/F equivalence: passed
- N_down_0.7: 0

## Matching sanity

- Matched proposal ratio: 0.135463
- Matched unique GT: 13477 / 14257

## Detection results

| Method             | 3D Easy | 3D Mod. | 3D Hard | BEV Mod. |
| ------------------ | ------: | ------: | ------: | -------: |
| Original VirConv-T | 95.6730 | 88.3919 | 87.7825 |  93.5918 |
| V6 F/F             | 95.6730 | 88.3919 | 87.7825 |  93.5918 |
| F/P                | 94.5481 | 87.8616 | 86.4705 |  93.1253 |
| Whole-box Oracle   | 94.8947 | 90.2029 | 88.0346 |  93.6823 |
| Oracle - F/F       | -0.7783 |  1.8111 |  0.2522 |   0.0905 |

## Mechanism diagnostics

| Slice    |      R_P |      G_P |      G_F | Delta IoU Oracle | N up 0.7 | N down 0.7 |
| -------- | -------: | -------: | -------: | ---------------: | -------: | ---------: |
| All      | 0.475517 | 0.016408 | 0.016008 |         0.007802 |      486 |          0 |
| Easy     | 0.460005 | 0.010630 | 0.011916 |         0.004890 |       11 |          0 |
| Moderate | 0.471466 | 0.017124 | 0.017420 |         0.008073 |      152 |          0 |
| Hard     | 0.462702 | 0.014194 | 0.015278 |         0.006567 |       85 |          0 |
| 0-15m    | 0.423543 | 0.010747 | 0.012946 |         0.004552 |       15 |          0 |
| 15-30m   | 0.461837 | 0.011952 | 0.012984 |         0.005520 |       64 |          0 |
| 30-45m   | 0.484786 | 0.017926 | 0.018250 |         0.008690 |      132 |          0 |
| 45m+     | 0.562753 | 0.027805 | 0.025052 |         0.015648 |      275 |          0 |

## Decision

`strong_go_full_v6_candidate`
