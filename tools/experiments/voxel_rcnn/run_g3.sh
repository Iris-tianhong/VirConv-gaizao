#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA="${DATA:-/mnt1/litianhong/kitti}"
MINI="${MINI:-/mnt1/litianhong/kitti_mini_1200_seed1024}"
OUT="${1:-/mnt1/litianhong/virconv_outputs/voxel_g3_$(date +%Y%m%d_%H%M%S)}"
echo "OUT=$OUT"
test -f tools/experiments/voxel_rcnn/run_mini.py && test -f pretrained/voxel_rcnn_car_84.54.pth || {
  echo 'Run at the root of your working VirConv G0/G2 checkout.' >&2
  exit 1
}
mkdir -p "$OUT"
mod=tools.experiments.voxel_rcnn
python -B -m unittest "$mod.test_g3" -v 2>&1 | tee -a "$OUT/tests.log"
python -B -u -m "$mod.run_g3" --data-root "$DATA" --mini "$MINI" --out "$OUT/smoke" --smoke 2>&1 | tee -a "$OUT/smoke.log"
python -B -u -m "$mod.run_g3" --data-root "$DATA" --mini "$MINI" --out "$OUT/full" 2>&1 | tee -a "$OUT/full.log"
python -B - "$OUT/full/comparison.csv" <<'PY'
import csv, math, sys
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
expected = [('G0',0)]+[(g,e) for e in range(1,5) for g in ('G3-1','G3-2')]
if [(r['group'],int(r['epoch'])) for r in rows] != expected:
    raise SystemExit('Incomplete paired evaluation')
keys = ['group','epoch','batch','steps','R40_moderate','R40_hard','critical_far_end_mae_cm',
        'good_far_end_mae_cm','rescued_vs_G0','lost_vs_G0','far_sparse_hits']
print(*keys)
for r in rows:
    if r['group'] != 'G0' and (r['batch'] != '4' or int(r['steps']) != int(r['epoch'])*300 or r['condition_match'] != 'True'):
        raise SystemExit('Unexpected training budget or pair mismatch')
    if not all(math.isfinite(float(r['R40_'+k])) for k in ('easy','moderate','hard')):
        raise SystemExit('Invalid KITTI metrics')
    print(*(r[k] or '-' for k in keys))
print('Results:',sys.argv[1])
PY
