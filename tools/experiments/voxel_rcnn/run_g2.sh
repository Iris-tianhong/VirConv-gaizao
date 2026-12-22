#!/usr/bin/env bash
# Run at the root of the same VirConv checkout used for G1.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA="${DATA:-/mnt1/litianhong/kitti}"
MINI="${MINI:-/mnt1/litianhong/kitti_mini_1200_seed1024}"
OUT="${1:-/mnt1/litianhong/virconv_outputs/voxel_g2_$(date +%Y%m%d_%H%M%S)}"
echo "OUT=$OUT"
test -f tools/experiments/voxel_rcnn/run_mini.py && test -f pretrained/voxel_rcnn_car_84.54.pth || {
  echo 'Run from VirConv root with the original G1 experiment files and weights.' >&2
  exit 1
}
mkdir -p "$OUT"
mod=tools.experiments.voxel_rcnn
python -B -m unittest "$mod.test_baseline" "$mod.test_g2" -v 2>&1 | tee -a "$OUT/tests.log"
python -B -u -m "$mod.run_g2" --data-root "$DATA" --mini "$MINI" --out "$OUT/smoke" --smoke 2>&1 | tee -a "$OUT/smoke.log"
python -B -u -m "$mod.run_g2" --data-root "$DATA" --mini "$MINI" --out "$OUT/full" 2>&1 | tee -a "$OUT/full.log"
python -B - "$OUT/full/comparison.csv" <<'PY'
import csv, sys
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
if len(rows) != 8 or any(not row['R40_moderate'] for row in rows):
    raise SystemExit('Expected eight full evaluations')
keys = ['group','epoch','steps','R40_moderate','far_refined70','far_hits','sparse_hits','far_sparse_hits','condition_match']
print(*keys)
for row in rows:
    print(*(row[k] for k in keys))
print('Results:',sys.argv[1])
PY
