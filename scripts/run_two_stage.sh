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
PRIOR_MAX_UMAP_FALLBACK_RATIO="${PRIOR_MAX_UMAP_FALLBACK_RATIO:-0.01}"
PRIOR_MAX_HDB_FALLBACK_RATIO="${PRIOR_MAX_HDB_FALLBACK_RATIO:-0.01}"
PRIOR_MAX_ALL_NOISE_RATIO="${PRIOR_MAX_ALL_NOISE_RATIO:-0.20}"
NUM_KNOWN_CLASSES="${NUM_KNOWN_CLASSES:-12}"

COMPLEX_MIX_RATIO="${COMPLEX_MIX_RATIO:-55,30,15}"
PRIOR_DROPOUT_P="${PRIOR_DROPOUT_P:-0.15}"
PRIOR_CORRUPTION_P="${PRIOR_CORRUPTION_P:-0.10}"
CONSISTENCY_WEIGHT="${CONSISTENCY_WEIGHT:-0.5}"
ARTIFACT_EVERY="${ARTIFACT_EVERY:-10}"
SOFT_NUM_WORKERS="${SOFT_NUM_WORKERS:-}"
SOFT_AMP_MODE="${SOFT_AMP_MODE:-auto}"
SOFT_SKIP_POST_EVAL="${SOFT_SKIP_POST_EVAL:-0}"
PHASE_A_MODE="${PHASE_A_MODE:-0}"
WARM_START_CKPT="${WARM_START_CKPT:-}"
PHASE_A_BASELINE_REPORT="${PHASE_A_BASELINE_REPORT:-}"
PHASE_A_FREEZE_EPOCHS="${PHASE_A_FREEZE_EPOCHS:-20}"
PHASE_A_BACKBONE_LR="${PHASE_A_BACKBONE_LR:-5e-5}"
PHASE_A_FUSION_LR="${PHASE_A_FUSION_LR:-4e-4}"
PHASE_A_GATE_MARGIN_MAIN="${PHASE_A_GATE_MARGIN_MAIN:-0.3}"
PHASE_A_GATE_MARGIN_VALID3="${PHASE_A_GATE_MARGIN_VALID3:-0.1}"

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
log_master "[two_stage] soft_num_workers=${SOFT_NUM_WORKERS:-auto}"
log_master "[two_stage] soft_amp=${SOFT_AMP_MODE}"
log_master "[two_stage] prior_gate: umap<=${PRIOR_MAX_UMAP_FALLBACK_RATIO} hdb<=${PRIOR_MAX_HDB_FALLBACK_RATIO} all_noise<=${PRIOR_MAX_ALL_NOISE_RATIO}"
log_master "[two_stage] soft_skip_post_eval=${SOFT_SKIP_POST_EVAL}"
log_master "[two_stage] targetmini_final_only=true"
log_master "[two_stage] num_known_classes=${NUM_KNOWN_CLASSES}"
log_master "[two_stage] complex_mix_ratio=${COMPLEX_MIX_RATIO} prior_dropout=${PRIOR_DROPOUT_P} prior_corruption=${PRIOR_CORRUPTION_P} consistency_weight=${CONSISTENCY_WEIGHT}"
log_master "[two_stage] artifact_every=${ARTIFACT_EVERY}"
log_master "[two_stage] phase_a_mode=${PHASE_A_MODE} freeze_epochs=${PHASE_A_FREEZE_EPOCHS}"

SOFT_EXTRA_ARGS=()
if [[ -n "$SOFT_NUM_WORKERS" ]]; then
  SOFT_EXTRA_ARGS+=(--num_workers "$SOFT_NUM_WORKERS")
fi
if [[ "$SOFT_SKIP_POST_EVAL" == "1" || "$SOFT_SKIP_POST_EVAL" == "true" || "$SOFT_SKIP_POST_EVAL" == "TRUE" ]]; then
  SOFT_EXTRA_ARGS+=(--skip_post_eval)
fi
if [[ "$PHASE_A_MODE" == "1" || "$PHASE_A_MODE" == "true" || "$PHASE_A_MODE" == "TRUE" ]]; then
  if [[ -z "$WARM_START_CKPT" ]]; then
    echo "PHASE_A_MODE requires WARM_START_CKPT" >&2
    exit 2
  fi
  if [[ -z "$PHASE_A_BASELINE_REPORT" ]]; then
    echo "PHASE_A_MODE requires PHASE_A_BASELINE_REPORT" >&2
    exit 2
  fi
  SOFT_EXTRA_ARGS+=(
    --phase_a_mode
    --warm_start_ckpt "$WARM_START_CKPT"
    --phase_a_baseline_report "$PHASE_A_BASELINE_REPORT"
    --phase_a_freeze_epochs "$PHASE_A_FREEZE_EPOCHS"
    --phase_a_backbone_lr "$PHASE_A_BACKBONE_LR"
    --phase_a_fusion_lr "$PHASE_A_FUSION_LR"
    --phase_a_gate_margin_main "$PHASE_A_GATE_MARGIN_MAIN"
    --phase_a_gate_margin_valid3 "$PHASE_A_GATE_MARGIN_VALID3"
  )
fi

run_stage audit_and_prior \
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  stdbuf -oL -eL python audit_baseline_structure.py \
    --cuda "$CUDA_ID" \
    --batch_size "$BATCH_SIZE" \
    --num_layers "$NUM_LAYERS" \
    --ratio "$RATIO" \
    --ls "$LS" \
    --ss "$SS" \
    --dp "$DP" \
    --hard "$HARD" \
    --dump_windows "$WINDOWS_DIR" \
    --with_priors \
    --prior_out_dir "$PRIOR_DIR" \
    --num_known_classes "$NUM_KNOWN_CLASSES" \
    --prior_n_jobs "$PRIOR_N_JOBS" \
    --prior_chunk_size "$PRIOR_CHUNK_SIZE" \
    --prior_backend "$PRIOR_BACKEND" \
    --prior_max_umap_fallback_ratio "$PRIOR_MAX_UMAP_FALLBACK_RATIO" \
    --prior_max_hdb_fallback_ratio "$PRIOR_MAX_HDB_FALLBACK_RATIO" \
    --prior_max_all_noise_ratio "$PRIOR_MAX_ALL_NOISE_RATIO"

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
    --num_known_classes "$NUM_KNOWN_CLASSES" \
    --complex_mix_ratio "$COMPLEX_MIX_RATIO" \
    --prior_dropout_p "$PRIOR_DROPOUT_P" \
    --prior_corruption_p "$PRIOR_CORRUPTION_P" \
    --consistency_weight "$CONSISTENCY_WEIGHT" \
    --artifact_every "$ARTIFACT_EVERY" \
    --amp "$SOFT_AMP_MODE" \
    --plot_mode "$PLOT_MODE" \
    "${SOFT_EXTRA_ARGS[@]}"

log_master "[two_stage] done: $(date '+%F %T')"
