#!/usr/bin/env bash
set -euo pipefail
OLD="${1:-/mnt/sdb1/jiangjiazheng/virconv_outputs/v15/baseline_best_ground_probe}"
OUT="${2:-/mnt/sdb1/jiangjiazheng/virconv_outputs/v15/baseline_best_ground_balanced}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python -m unittest tools.experiments.v15.test_probe_followup tools.experiments.v15.test_ground_probe -v
python -m tools.experiments.v15.probe_followup diagnose --cache "$OLD/cache" --probes "$OLD/probes" --evaluation "$OLD/evaluation" --out "$OUT/diagnostics_old"
python -m tools.experiments.v15.probe_followup balanced --cache "$OLD/cache" --out "$OUT/probes"
python -m tools.experiments.v15.ground_probe evaluate --cache "$OLD/cache" --probes "$OUT/probes" --out "$OUT/evaluation"
