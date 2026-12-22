#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA="${DATA:-/mnt1/litianhong/kitti}"
MINI="${MINI:-/mnt1/litianhong/kitti_mini_1200_seed1024}"
OUT="${1:-/mnt1/litianhong/virconv_outputs/voxel_bev_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "OUT=$OUT"
mod=tools.experiments.voxel_rcnn.bev
python -B -m unittest "$mod.test_bev" -v 2>&1 | tee -a "$OUT/tests.log"
run_bev() {
    python -B -u -m "$mod.run" --data-root "$DATA" --mini "$MINI" "$@"
}
if [[ ! -f "$OUT/smoke.ok" ]]; then
    run_bev --out "$OUT/smoke" --smoke 2>&1 | tee -a "$OUT/smoke.log"
    touch "$OUT/smoke.ok"
fi
run_bev --out "$OUT/full" --until 6 2>&1 | tee -a "$OUT/full.log"
python -B - "$OUT/full/comparison.csv" <<'PY'
import csv, sys
with open(sys.argv[1]) as f:
    rows = {r['group']: r for r in csv.DictReader(f) if r['epoch']=='6'}
assert set(rows) == {'original', 'base', 'lol', 'overlock', 'lsnet'}
for name, r in rows.items():
    assert int(r['updates']) == 1800 and int(r['batch']) == 4
    print(name, r['moderate'], 'delta vs base', round(float(r['moderate'])-float(rows['base']['moderate']), 4))
PY
