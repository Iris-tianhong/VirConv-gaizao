#!/usr/bin/env bash
# E0-E7 x 3 random seeds ablation runner (supports 1-GPU or multi-GPU DDP, custom feature cache root,
# KITTI-mini screening or full KITTI train/val verification, and post-training no-GT-sampling fine-tuning).
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data/kitti}"
FEAT_ROOT="${FEAT_ROOT:-}"
SUBSET_DIR="${SUBSET_DIR:-}"
OUT_ROOT="${OUT_ROOT:-output/fusion_ablation}"
SEEDS_STR="${SEEDS:-666 667 668}"
EXPS_STR="${EXPS:-E0_baseline E1_L1 E2_L2 E3_L3 E4_L1_L2 E5_L1_L3 E6_L2_L3 E7_L1_L2_L3}"
GPUS="${GPUS:-1}"
MASTER_PORT="${MASTER_PORT:-23271}"
SYNC_BN="${SYNC_BN:-0}"
WORKERS="${WORKERS:-4}"
BATCH_SIZE="${BATCH_SIZE:-}"
MAIN_EPOCHS="${MAIN_EPOCHS:-}"
LR_OVERRIDE="${LR_OVERRIDE:-}"
RUN_FINETUNE="${RUN_FINETUNE:-1}"
scheduled_flag="--scheduled_eval"
# Set BASELINE_GATE_MOD_R40 (e.g. 82.0 on full KITTI or 76.0 on KITTI-mini) to halt if E0 underperforms.
BASELINE_GATE_MOD_R40="${BASELINE_GATE_MOD_R40:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --feat-root) FEAT_ROOT="$2"; shift 2 ;;
    --subset-dir) SUBSET_DIR="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --seeds) SEEDS_STR="$2"; shift 2 ;;
    --exps) EXPS_STR="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --port) MASTER_PORT="$2"; shift 2 ;;
    --sync-bn) SYNC_BN=1; shift 1 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --epochs) MAIN_EPOCHS="$2"; shift 2 ;;
    --lr) LR_OVERRIDE="$2"; shift 2 ;;
    --no-finetune) RUN_FINETUNE=0; shift 1 ;;
    --baseline-gate) BASELINE_GATE_MOD_R40="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

read -r -a SEEDS_ARR <<< "$SEEDS_STR"
read -r -a EXPS_ARR <<< "$EXPS_STR"

MODE_TAG="full"
EXTRA_ARGS=()
if [[ -n "$SUBSET_DIR" ]]; then
  MODE_TAG="mini"
  EXTRA_ARGS+=(--subset_dir "$SUBSET_DIR")
fi
if [[ -n "$FEAT_ROOT" ]]; then
  EXTRA_ARGS+=(--feat_root "$FEAT_ROOT")
fi
if [[ -n "$BATCH_SIZE" ]]; then
  EXTRA_ARGS+=(--batch_size "$BATCH_SIZE")
fi
if [[ "$SYNC_BN" == "1" ]]; then
  EXTRA_ARGS+=(--sync_bn)
fi

MAIN_ONLY_ARGS=()
if [[ -n "$MAIN_EPOCHS" ]]; then
  MAIN_ONLY_ARGS+=(--epochs "$MAIN_EPOCHS")
fi
SET_ARGS=()
if [[ -n "$LR_OVERRIDE" ]]; then
  SET_ARGS+=(--set OPTIMIZATION.LR "$LR_OVERRIDE")
fi

if [[ "$GPUS" -gt 1 ]]; then
  LAUNCHER_CMD=(torchrun --nproc_per_node="$GPUS" --master_port="$MASTER_PORT" -m tools.train --launcher pytorch --tcp_port "$MASTER_PORT")
else
  LAUNCHER_CMD=(python -B -m tools.train --launcher none)
fi

echo "=================================================================="
echo "Fusion v1 Ablation | mode=${MODE_TAG} | gpus=${GPUS} | data=${DATA_ROOT}"
echo "Feat root:   ${FEAT_ROOT:-<DATA_ROOT> (default)}"
echo "Experiments: ${EXPS_ARR[*]}"
echo "Seeds:       ${SEEDS_ARR[*]}"
echo "Out root:    ${OUT_ROOT}/${MODE_TAG}"
echo "=================================================================="

for exp in "${EXPS_ARR[@]}"; do
  cfg_path="tools/cfgs/models/kitti/fusion/${exp}.yaml"
  if [[ ! -f "$cfg_path" ]]; then
    echo "[ERROR] Missing config: $cfg_path" >&2
    exit 1
  fi

  for seed in "${SEEDS_ARR[@]}"; do
    run_dir="${OUT_ROOT}/${MODE_TAG}/${exp}/seed_${seed}/main"
    echo "[Stage 1: Main Train] exp=${exp} seed=${seed} -> ${run_dir}"
    "${LAUNCHER_CMD[@]}" \
      --cfg_file "$cfg_path" \
      --data_root "$DATA_ROOT" \
      --workers "$WORKERS" \
      --fix_random_seed \
      --seed "$seed" \
      $scheduled_flag \
      --output_dir "$run_dir" \
      "${EXTRA_ARGS[@]}" \
      "${MAIN_ONLY_ARGS[@]}" \
      "${SET_ARGS[@]}"

    final_ckpt=$(ls -1v "${run_dir}/ckpt"/checkpoint_epoch_*.pth 2>/dev/null | tail -n 1 || true)
    if [[ -z "$final_ckpt" && -f "${run_dir}/ckpt/best.pth" ]]; then
      final_ckpt="${run_dir}/ckpt/best.pth"
    fi
    if [[ -z "$final_ckpt" ]]; then
      echo "[ERROR] No checkpoint produced in ${run_dir}/ckpt" >&2
      exit 1
    fi

    if [[ "$exp" == "E0_baseline" && -f "${run_dir}/best.json" ]]; then
      python - "$run_dir/best.json" "$BASELINE_GATE_MOD_R40" <<'PY'
import json, sys
best = json.loads(open(sys.argv[1], encoding="utf-8").read())
gate = float(sys.argv[2])
score = float(best.get("score", 0.0))
print(f"[E0 Check] best Car_3d/moderate_R40 = {score:.4f} (epoch {best.get('epoch')}), gate = {gate:.4f}")
if gate > 0 and score < gate:
    print(f"[ABORT] E0 baseline ({score:.4f}) is below gate ({gate:.4f}). Stop and diagnose E0 first!", file=sys.stderr)
    sys.exit(2)
PY
    fi

    if [[ "$RUN_FINETUNE" == "1" ]]; then
      ft_dir="${OUT_ROOT}/${MODE_TAG}/${exp}/seed_${seed}/finetune_no_gts"
      echo "[Stage 2: No-GT-Sampling Tail Finetune] exp=${exp} seed=${seed} from ${final_ckpt} -> ${ft_dir}"
      "${LAUNCHER_CMD[@]}" \
        --cfg_file "$cfg_path" \
        --data_root "$DATA_ROOT" \
        --workers "$WORKERS" \
        --fix_random_seed \
        --seed "$seed" \
        --pretrained_model "$final_ckpt" \
        --finetune_no_gt_sampling \
        --output_dir "$ft_dir" \
        "${EXTRA_ARGS[@]}"
    fi
  done
done

echo "[Summary] Aggregating ablation metrics..."
python -B tools/scripts/summarize_ablation.py --ablation-dir "${OUT_ROOT}/${MODE_TAG}"
