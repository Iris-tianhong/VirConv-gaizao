#!/usr/bin/env bash
set -euo pipefail
# Run from repository root; baseline path supplied explicitly.
BASELINE="${1:?Usage: bash tools/experiments/v15/run_ground_probe.sh BASELINE_DIR [OUT_ROOT]}"
OUT="${2:-/mnt/sdb1/jiangjiazheng/virconv_outputs/v15/baseline_best_ground_probe}"
DATA="${DATA_ROOT:-/mnt/sdb1/jiangjiazheng/kitti}"
SUBSET="${SUBSET_DIR:-/mnt/sdb1/jiangjiazheng/kitti_mini_1200_seed1024}"
CHECKPOINT_SHA="7051ab48edf2133ed9a5a35b58908b80db1af0e61cbaf5117575107765575598"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__)'
python -m unittest tools.experiments.v15.test_ground_probe -v
python -m tools.experiments.v15.ground_probe export --baseline "$BASELINE" --expected-sha256 "$CHECKPOINT_SHA" --data-root "$DATA" --subset-dir "$SUBSET" --max-frames 2 --out "$OUT/smoke_cache"
python -m tools.experiments.v15.ground_probe evaluate --cache "$OUT/smoke_cache" --smoke --out "$OUT/smoke_replay"
python -m tools.experiments.v15.ground_probe export --baseline "$BASELINE" --expected-sha256 "$CHECKPOINT_SHA" --data-root "$DATA" --subset-dir "$SUBSET" --out "$OUT/cache"
python -m tools.experiments.v15.ground_probe fit --cache "$OUT/cache" --out "$OUT/probes"
python -m tools.experiments.v15.ground_probe evaluate --cache "$OUT/cache" --probes "$OUT/probes" --out "$OUT/evaluation"
