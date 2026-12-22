#!/usr/bin/env bash
# Launch from the VirConv root. Pass the same output directory to resume.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA="${DATA:-/mnt1/litianhong/kitti}"
MINI="${MINI:-/mnt1/litianhong/kitti_mini_1200_seed1024}"
OUT="${1:-/mnt1/litianhong/virconv_outputs/voxel_g_mini_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "OUT=$OUT"
mod=tools.experiments.voxel_rcnn
python -B -m unittest "$mod.test_baseline" "$mod.test_mini" -v 2>&1 | tee -a "$OUT/tests.log"
python -B -u -m "$mod.run_mini" --data-root "$DATA" --mini "$MINI" --out "$OUT/smoke" --smoke 2>&1 | tee -a "$OUT/smoke.log"
python -B -u -m "$mod.run_mini" --data-root "$DATA" --mini "$MINI" --out "$OUT/full" 2>&1 | tee -a "$OUT/full.log"
python -B - "$OUT/full/comparison.csv" <<'PY'
import csv, sys
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 13 and all(r['R40_moderate'] for r in rows)
print('Group  epoch  steps  R40_Moderate  rescued_vs_FT  lost_vs_FT')
for row in rows:
    print(*(row[k] or '-' for k in ['group','epoch','steps','R40_moderate','rescued_vs_G0-FT','lost_vs_G0-FT']))
print('Results:', sys.argv[1])
PY
