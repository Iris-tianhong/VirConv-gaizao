# B 从头按 Batch=4 重训

独立入口 `train_s0_screening_bs4.py`，保留原 BS1/BS2 文件，不修改正在运行实验的源码。
从 seed1024 随机初始化开始，不读取旧 B 的模型、优化器或训练进度。
本次按用户要求跳过 smoke，不重新训练 A。

真实四帧拼批，梯度累积=1；3712帧每轮928次更新，60轮共55680次。
AdamW betas=(0.9,0.99)、weight_decay=0.01、梯度裁剪10。
学习率仍是前3轮0.0003升到0.003，随后余弦下降到0.00003，不因 batch 翻倍而加大学习率。
训练体素上限仍为每帧24k；验证仍为BS1、原生3视角。
保存10/20/30/40/50/60轮及51–59轮，固定第60轮为主结果。

只需在已经上传过完整 v10 的服务器上，新增本次的 `train_s0_screening_bs4.py`。
可选上传本说明和 `test_s0_screening_bs4.py`。不覆盖原 BS2 文件，不需要重新上传数据。

```bash
PROJECT=~/VirConv
DATA=/mnt/sdb1/jiangjiazheng/kitti
OUT=/mnt/sdb1/jiangjiazheng/virconv_outputs/v10/s0_bs4_cosine
cd "$PROJECT"
export CUDA_VISIBLE_DEVICES=0

python -m tools.experiments.v10.train_s0_screening_bs4 \
  --cfg-file tools/cfgs/models/kitti/VirConv-T.yaml \
  --data-root "$DATA" \
  --frozen-lookup "$PROJECT/output/v10/s0_p/frozen_lookup.json" \
  --variant B --output-dir "$OUT/B" --save-tail
```

项目若不在 `~/VirConv`，修改 PROJECT。输出目录必须是新目录；保留旧 BS2/B 结果。
确认启动日志含 `B BS4`、每轮迭代上限928。
本次从头运行不要加 `--resume` 或 `--init-checkpoint`。
以后这个 BS4 运行中断时，在同一命令末尾加 `--resume` 即可从最新完整 epoch 恢复。
不要指向旧 BS2 的 latest.pth。

新 B 的 batch 和更新次数与旧 BS2/C/D 不同，不应作为同配方受控比较。
现有四组比较工具会拒绝 BS4 结果，避免混入旧 BS1/BS2 对比。
4090 的完整训练显存是否足够仍以实际运行为准；本地只验证CPU数据路径和学习率逻辑。

测试：`python -m unittest tools.experiments.v10.test_s0_screening_bs4 -v`。
