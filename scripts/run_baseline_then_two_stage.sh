#!/usr/bin/env bash
set -euo pipefail

# One-command pipeline:
# 1) baseline
# 2) two-stage (audit windows + prior cache + soft fusion)
#
# This script forwards all env vars consumed by:
#   - scripts/run_baseline.sh
#   - scripts/run_two_stage.sh
#
# Commonly used env vars:
#   CUDA_ID, BATCH_SIZE, NUM_LAYERS, RATIO, LS, SS, DP, HARD, MAX_EPOCH
# Baseline-only:
#   NUM_WORKERS, MIX_N_JOBS, AMP_MODE, RG
# Two-stage-only:
#   WINDOWS_DIR, PRIOR_DIR, PRIOR_N_JOBS, PRIOR_CHUNK_SIZE, PRIOR_BACKEND
#   SOFT_NUM_WORKERS, SOFT_AMP_MODE
#   NUM_KNOWN_CLASSES, COMPLEX_MIX_RATIO, PRIOR_DROPOUT_P, PRIOR_CORRUPTION_P, CONSISTENCY_WEIGHT

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

export PYTHONUNBUFFERED=1
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:n_jobs value .* overridden to 1 by setting random_state.*:UserWarning}"

mkdir -p logs saved_models saved_figs

RUN_TS="$(date +%F_%H-%M-%S)"
RUN_DIR="logs/baseline_then_two_stage_${RUN_TS}"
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

log_master "[pipeline] start: $(date '+%F %T')"
log_master "[pipeline] cwd: $PROJECT_DIR"
log_master "[pipeline] run_dir: $RUN_DIR"
log_master "[pipeline] baseline -> two_stage"

run_stage baseline bash scripts/run_baseline.sh

LATEST_BASELINE_CKPT="$(ls -1t saved_models/*best_valid3f1.pth 2>/dev/null | head -n 1 || true)"
LATEST_BASELINE_REPORT="$(ls -1t logs/*_final_report.json 2>/dev/null | head -n 1 || true)"
if [[ -z "$LATEST_BASELINE_CKPT" ]]; then
  log_master "[pipeline] ERROR: baseline best checkpoint not found under saved_models/"
  exit 2
fi
if [[ -z "$LATEST_BASELINE_REPORT" ]]; then
  log_master "[pipeline] ERROR: baseline final report not found under logs/"
  exit 2
fi
log_master "[pipeline] baseline_best_ckpt: $LATEST_BASELINE_CKPT"
log_master "[pipeline] baseline_final_report: $LATEST_BASELINE_REPORT"

export PHASE_A_MODE="${PHASE_A_MODE:-1}"
export WARM_START_CKPT="${WARM_START_CKPT:-$LATEST_BASELINE_CKPT}"
export PHASE_A_BASELINE_REPORT="${PHASE_A_BASELINE_REPORT:-$LATEST_BASELINE_REPORT}"
log_master "[pipeline] phase_a_mode=$PHASE_A_MODE"
log_master "[pipeline] warm_start_ckpt=$WARM_START_CKPT"
log_master "[pipeline] phase_a_baseline_report=$PHASE_A_BASELINE_REPORT"

run_stage two_stage bash scripts/run_two_stage.sh

LATEST_TWO_STAGE_REPORT="$(ls -1t logs/*_final_report.json 2>/dev/null | head -n 1 || true)"
if [[ -z "$LATEST_TWO_STAGE_REPORT" ]]; then
  log_master "[pipeline] WARNING: two-stage final report not found, skip deploy decision"
else
  DECISION_JSON="${RUN_DIR}/deploy_decision.json"
  run_stage deploy_decision \
    python scripts/select_deploy_model.py \
      --baseline_report "$LATEST_BASELINE_REPORT" \
      --two_stage_report "$LATEST_TWO_STAGE_REPORT" \
      --out "$DECISION_JSON"
fi

log_master "[pipeline] done: $(date '+%F %T')"
log_master "[pipeline] logs: $RUN_DIR"
