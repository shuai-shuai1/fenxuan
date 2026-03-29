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
MAX_EPOCH="${MAX_EPOCH:-400}"
PLOT_MODE="${PLOT_MODE:-save_only}"

WINDOWS_DIR="${WINDOWS_DIR:-artifacts/windows_fixed_full}"
PRIOR_DIR="${PRIOR_DIR:-artifacts/prior_cache}"
PRIOR_N_JOBS="${PRIOR_N_JOBS:-4}"
PRIOR_CHUNK_SIZE="${PRIOR_CHUNK_SIZE:-64}"
PRIOR_BACKEND="${PRIOR_BACKEND:-loky}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

export PYTHONUNBUFFERED=1
mkdir -p logs saved_models saved_figs

RUN_TS="$(date +%F_%H-%M-%S)"
RUN_DIR="logs/two_stage_${RUN_TS}"
mkdir -p "$RUN_DIR"
MASTER_LOG="${RUN_DIR}/master.log"

log_master() {
  echo "$1" | tee -a "$MASTER_LOG"
}

run_stage() {
  local stage_name="$1"
  shift
  local stage_log="${RUN_DIR}/${stage_name}.log"
  log_master "[${stage_name}] start: $(date '+%F %T')"
  log_master "[${stage_name}] cmd: $*"
  "$@" 2>&1 | tee "$stage_log"
  log_master "[${stage_name}] done: $(date '+%F %T')"
}

log_master "[two_stage] start: $(date '+%F %T')"
log_master "[two_stage] cwd: $PROJECT_DIR"
log_master "[two_stage] run_dir: $RUN_DIR"
log_master "[two_stage] cuda=${CUDA_ID} batch_size=${BATCH_SIZE} max_epoch=${MAX_EPOCH}"

run_stage audit \
  stdbuf -oL -eL python audit_baseline_structure.py \
    --cuda "$CUDA_ID" \
    --batch_size "$BATCH_SIZE" \
    --num_layers "$NUM_LAYERS" \
    --ratio "$RATIO" \
    --ls "$LS" \
    --ss "$SS" \
    --dp "$DP" \
    --hard "$HARD" \
    --dump_windows "$WINDOWS_DIR"

run_stage prior_cache \
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  stdbuf -oL -eL python -m presort_ebdsc.build_prior_cache \
    --windows_dir "$WINDOWS_DIR" \
    --out_dir "$PRIOR_DIR" \
    --n_jobs "$PRIOR_N_JOBS" \
    --chunk_size "$PRIOR_CHUNK_SIZE" \
    --parallel_backend "$PRIOR_BACKEND"

run_stage soft_fusion \
  stdbuf -oL -eL python train_soft_fusion.py \
    --cuda "$CUDA_ID" \
    --windows_dir "$WINDOWS_DIR" \
    --prior_dir "$PRIOR_DIR" \
    --batch_size "$BATCH_SIZE" \
    --num_layers "$NUM_LAYERS" \
    --ratio "$RATIO" \
    --ls "$LS" \
    --ss "$SS" \
    --dp "$DP" \
    --hard "$HARD" \
    --max_epoch "$MAX_EPOCH" \
    --plot_mode "$PLOT_MODE"

log_master "[two_stage] done: $(date '+%F %T')"
