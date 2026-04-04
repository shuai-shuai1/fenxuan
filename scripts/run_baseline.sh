#!/usr/bin/env bash
set -euo pipefail

# TitanV-friendly defaults (override with env vars if needed)
CUDA_ID="${CUDA_ID:-0}"
BATCH_SIZE="${BATCH_SIZE:-12}"
NUM_LAYERS="${NUM_LAYERS:-24}"
RATIO="${RATIO:-2}"
LS="${LS:-51}"
SS="${SS:-5}"
DP="${DP:-0.5}"
HARD="${HARD:-80}"
RG="${RG:-1}"
MAX_EPOCH="${MAX_EPOCH:-400}"
PLOT_MODE="${PLOT_MODE:-save_only}"
NUM_WORKERS="${NUM_WORKERS:-}"
MIX_N_JOBS="${MIX_N_JOBS:-}"
AMP_MODE="${AMP_MODE:-auto}"
ARTIFACT_EVERY="${ARTIFACT_EVERY:-10}"
TARGETMINI_SIZE1="${TARGETMINI_SIZE1:-10}"
TARGETMINI_SIZE2="${TARGETMINI_SIZE2:-100}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

export PYTHONUNBUFFERED=1
mkdir -p logs saved_models saved_figs

RUN_TS="$(date +%F_%H-%M-%S)"
LOG_FILE="logs/baseline_${RUN_TS}.log"

{
  echo "[baseline] start: $(date '+%F %T')"
  echo "[baseline] cwd: $PROJECT_DIR"
  echo "[baseline] cuda_id=${CUDA_ID} batch_size=${BATCH_SIZE} max_epoch=${MAX_EPOCH}"
  echo "[baseline] num_workers=${NUM_WORKERS:-auto} mix_n_jobs=${MIX_N_JOBS:-auto} amp=${AMP_MODE}"
  echo "[baseline] best checkpoint selected by valid3 macro-f1; targetmini final-report only"
  echo "[baseline] targetmini_size=${TARGETMINI_SIZE1}x${TARGETMINI_SIZE2}"
  echo "[baseline] artifact_every=${ARTIFACT_EVERY}"
  echo "[baseline] log: $LOG_FILE"
} | tee "$LOG_FILE"

EXTRA_ARGS=()
if [[ -n "$NUM_WORKERS" ]]; then
  EXTRA_ARGS+=(--num_workers "$NUM_WORKERS")
fi
if [[ -n "$MIX_N_JOBS" ]]; then
  EXTRA_ARGS+=(--mix_n_jobs "$MIX_N_JOBS")
fi

stdbuf -oL -eL python tcn_pos_all.py \
  --cuda "$CUDA_ID" \
  --batch_size "$BATCH_SIZE" \
  --num_layers "$NUM_LAYERS" \
  --ratio "$RATIO" \
  --ls "$LS" \
  --ss "$SS" \
  --dp "$DP" \
  --hard "$HARD" \
  --rg "$RG" \
  --max_epoch "$MAX_EPOCH" \
  --artifact_every "$ARTIFACT_EVERY" \
  --targetmini_size1 "$TARGETMINI_SIZE1" \
  --targetmini_size2 "$TARGETMINI_SIZE2" \
  --amp "$AMP_MODE" \
  --plot_mode "$PLOT_MODE" \
  "${EXTRA_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"

echo "[baseline] done: $(date '+%F %T')" | tee -a "$LOG_FILE"
