# V3
先对每个方法运行 `--stats_only --max_samples 3`，再以同一 seed 运行：
```bash
for spec in 'stvd 0.2' 'random_native_bin 0.2' 'diversity 0.1' 'diversity 0.2' 'diversity 0.4'; do set -- $spec; python -m tools.experiments.run_diversity_v3_eval --strategy "$1" --coarse_size "$2" --seed 1024 --batch_size 1 --workers 0 --save_to_file || exit $?; done
```
每个输出目录运行 `python -m tools.experiments.validate_diversity_v3 --statistics 输出目录/voxel_statistics.jsonl`；通过后才比较 AP。
