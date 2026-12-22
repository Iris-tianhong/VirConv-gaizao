#!/usr/bin/env bash
set -euo pipefail

CACHE="${1:?Usage: bash tools/experiments/ray_roi/run_grid.sh V17_CACHE OUTPUT_DIR}"
OUTPUT="${2:?Usage: bash tools/experiments/ray_roi/run_grid.sh V17_CACHE OUTPUT_DIR}"

python -B -m unittest tools.experiments.ray_roi.test_ray_roi -v
python -m tools.experiments.ray_roi.run fit \
  --cache "$CACHE" --head grid --seed 666 --epochs 20 --batch-size 128 --lr 0.001 \
  --out "$OUTPUT/heads"
python -m tools.experiments.ray_roi.run evaluate \
  --cache "$CACHE" --heads "$OUTPUT/heads" --out "$OUTPUT/evaluation"
