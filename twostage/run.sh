#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CUDA_ID="${CUDA_ID:-0}"
BATCH_SIZE="${BATCH_SIZE:-40}"
LR="${LR:--1}"
LR_SCHEDULER_MODE="${LR_SCHEDULER_MODE:-fixed}"
LR_STEP_SIZE="${LR_STEP_SIZE:-50}"
LR_MILESTONES="${LR_MILESTONES:-}"
LR_GAMMA="${LR_GAMMA:-0.5}"
NUM_WORKERS="${NUM_WORKERS:-4}"
NUM_LAYERS="${NUM_LAYERS:-24}"
RATIO="${RATIO:-2}"
LS="${LS:-51}"
SS="${SS:-5}"
DP="${DP:-0.5}"
HARD="${HARD:-80}"
MAX_EPOCH="${MAX_EPOCH:-100}"
SEED="${SEED:-3407}"
DATASET_VERSION_ROOT="${DATASET_VERSION_ROOT:-}"
USE_ATTENTION="${USE_ATTENTION:-0}"
AMP="${AMP:-auto}"
GRAD_CLIP="${GRAD_CLIP:-0.5}"
NONFINITE_POLICY="${NONFINITE_POLICY:-skip}"
GATE_BIAS_INIT="${GATE_BIAS_INIT:--1.2}"
GATE_ATTN_BIAS_INIT="${GATE_ATTN_BIAS_INIT:--0.2}"
QUALITY_FLOOR="${QUALITY_FLOOR:-0.15}"
QUALITY_CONF_WEIGHT="${QUALITY_CONF_WEIGHT:-0.6}"
QUALITY_MARGIN_WEIGHT="${QUALITY_MARGIN_WEIGHT:-0.4}"
PRIOR_SUPPRESS_FLOOR="${PRIOR_SUPPRESS_FLOOR:-0.05}"
ATTN_SUPPRESS_FLOOR="${ATTN_SUPPRESS_FLOOR:-0.30}"
G_ATTN_FLOOR="${G_ATTN_FLOOR:-0.01}"
G_PRIOR_CAP="${G_PRIOR_CAP:-0.22}"
G_ATTN_CAP="${G_ATTN_CAP:-0.25}"
ENABLE_RCVG="${ENABLE_RCVG:-0}"
RCVG_CUTOFF="${RCVG_CUTOFF:-0.65}"
RCVG_TEMP="${RCVG_TEMP:-0.10}"
RCVG_MAX_SUPPRESS="${RCVG_MAX_SUPPRESS:-0.12}"
RCVG_MIN_KEEP="${RCVG_MIN_KEEP:-0.88}"
ANCHOR_LOSS_WEIGHT="${ANCHOR_LOSS_WEIGHT:-0.7}"
ATTN_LOSS_WEIGHT="${ATTN_LOSS_WEIGHT:-0.05}"
LABEL_SMOOTHING="${LABEL_SMOOTHING:-0.02}"
BEST_MODE_POLICY="${BEST_MODE_POLICY:-no_harm}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-20}"
EARLY_STOP_MIN_DELTA="${EARLY_STOP_MIN_DELTA:-0.0001}"
EARLY_STOP_MIN_EPOCH="${EARLY_STOP_MIN_EPOCH:-25}"
CHECKPOINT_SELECT="${CHECKPOINT_SELECT:-joint}"
JOINT_VALID_WEIGHT="${JOINT_VALID_WEIGHT:-0.55}"
JOINT_MINI_WEIGHT="${JOINT_MINI_WEIGHT:-0.45}"
TARGETMINI_SOFT_GUARD="${TARGETMINI_SOFT_GUARD:-1}"
TARGETMINI_LOSS_GUARD="${TARGETMINI_LOSS_GUARD:-0.02}"
TARGETMINI_ACC_GUARD="${TARGETMINI_ACC_GUARD:-0.005}"
FUSED_PREFER_ENABLE="${FUSED_PREFER_ENABLE:-1}"
FUSED_PREFER_LOSS_TOL="${FUSED_PREFER_LOSS_TOL:-0.0015}"
FUSED_PREFER_ACC_TOL="${FUSED_PREFER_ACC_TOL:-0.0003}"
STRICT_STAGE1_GATE="${STRICT_STAGE1_GATE:-1}"
USE_VALID_FOR_PRIOR_FIT="${USE_VALID_FOR_PRIOR_FIT:-1}"
USE_VALID_FOR_ROBUST_STATS="${USE_VALID_FOR_ROBUST_STATS:-1}"
PRIOR_AUTOTUNE="${PRIOR_AUTOTUNE:-1}"
PRIOR_CALIBRATE="${PRIOR_CALIBRATE:-1}"
PRIOR_TUNE_USE_TARGET="${PRIOR_TUNE_USE_TARGET:-1}"
PRIOR_TUNE_USE_TESTING_LOADER="${PRIOR_TUNE_USE_TESTING_LOADER:-0}"
USE_TARGET_FOR_WEAKZONE_REF="${USE_TARGET_FOR_WEAKZONE_REF:-1}"
TRAIN_ROUNDS="${TRAIN_ROUNDS:-1}"
VALID_ROUNDS="${VALID_ROUNDS:-1}"
TRAIN_POOL_COUNT="${TRAIN_POOL_COUNT:-5}"
TRAIN_POOL_SEED_STRIDE="${TRAIN_POOL_SEED_STRIDE:-1000}"
POOL_CYCLE_EPOCHS="${POOL_CYCLE_EPOCHS:-4}"
POOL_WARMUP_EPOCHS="${POOL_WARMUP_EPOCHS:-0}"
UMAP_SEEDED="${UMAP_SEEDED:-0}"
UMAP_N_JOBS="${UMAP_N_JOBS:--1}"
HDBSCAN_CORE_DIST_N_JOBS="${HDBSCAN_CORE_DIST_N_JOBS:--1}"
DATA_PARALLEL_BACKEND="${DATA_PARALLEL_BACKEND:-threading}"
DATA_BUILD_BACKEND="${DATA_BUILD_BACKEND:-$DATA_PARALLEL_BACKEND}"
STAGE1_FEAT_BACKEND="${STAGE1_FEAT_BACKEND:-serial}"
DATA_N_JOBS="${DATA_N_JOBS:--1}"
PAIR_SAMPLER_ENABLE="${PAIR_SAMPLER_ENABLE:-0}"
PAIR_SAMPLER_PAIRS="${PAIR_SAMPLER_PAIRS:-2-9,3-4,7-10}"
PAIR_SAMPLER_DIRECTED_PAIRS="${PAIR_SAMPLER_DIRECTED_PAIRS:-11-7,11-8}"
PAIR_SAMPLER_HARD_Q="${PAIR_SAMPLER_HARD_Q:-0.22}"
PAIR_SAMPLER_BASE_BOOST="${PAIR_SAMPLER_BASE_BOOST:-1.08}"
PAIR_SAMPLER_HARD_BOOST="${PAIR_SAMPLER_HARD_BOOST:-1.40}"
PAIR_SAMPLER_WEIGHT_CAP="${PAIR_SAMPLER_WEIGHT_CAP:-1.80}"
PAIR_SAMPLER_SCORE_MODE="${PAIR_SAMPLER_SCORE_MODE:-auto}"
PAIR_SAMPLER_REFRESH_EPOCHS="${PAIR_SAMPLER_REFRESH_EPOCHS:-2}"

FORCE_BUILD_PRIORS="${FORCE_BUILD_PRIORS:-0}"

mkdir -p logs saved_models saved_figs artifacts/windows artifacts/priors
TS="$(date +%F_%H-%M-%S)"
LOG_FILE="logs/twostage_${TS}.log"

sanitize_alloc_conf() {
  local raw="${1:-}"
  # Workaround for allocator internal assert observed with expandable_segments:True on some torch/cuda builds.
  local cleaned="${raw}"
  cleaned="$(echo "$cleaned" | sed -E 's/(^|,)expandable_segments:[Tt]rue(,|$)/,/g')"
  cleaned="$(echo "$cleaned" | sed -E 's/^,+//; s/,+$//; s/,+/,/g')"
  echo "$cleaned"
}

ALLOC_CONF_RAW="${PYTORCH_CUDA_ALLOC_CONF:-}"
ALLOC_CONF_EFFECTIVE="$(sanitize_alloc_conf "$ALLOC_CONF_RAW")"

if [[ "$ALLOC_CONF_RAW" != "$ALLOC_CONF_EFFECTIVE" ]]; then
  echo "[twostage] warning: removed expandable_segments:True from PYTORCH_CUDA_ALLOC_CONF to avoid allocator internal assert." | tee -a "$LOG_FILE"
fi
if [[ -n "$ALLOC_CONF_EFFECTIVE" ]]; then
  echo "[twostage] PYTORCH_CUDA_ALLOC_CONF(effective): $ALLOC_CONF_EFFECTIVE" | tee -a "$LOG_FILE"
else
  echo "[twostage] PYTORCH_CUDA_ALLOC_CONF(effective): <unset>" | tee -a "$LOG_FILE"
fi

run_py_with_alloc_conf() {
  if [[ -n "$ALLOC_CONF_EFFECTIVE" ]]; then
    env PYTORCH_CUDA_ALLOC_CONF="$ALLOC_CONF_EFFECTIVE" stdbuf -oL -eL "$PYTHON_BIN" "$@"
  else
    stdbuf -oL -eL "$PYTHON_BIN" "$@"
  fi
}

echo "[twostage] start: $(date '+%F %T')" | tee -a "$LOG_FILE"
echo "[twostage] log: $LOG_FILE" | tee -a "$LOG_FILE"
echo "[twostage] use_attention: $USE_ATTENTION" | tee -a "$LOG_FILE"
echo "[twostage] batch_size: $BATCH_SIZE lr: $LR amp: $AMP grad_clip: $GRAD_CLIP nonfinite_policy: $NONFINITE_POLICY strict_stage1_gate: $STRICT_STAGE1_GATE use_valid_for_prior_fit: $USE_VALID_FOR_PRIOR_FIT use_valid_for_robust_stats: $USE_VALID_FOR_ROBUST_STATS" | tee -a "$LOG_FILE"
echo "[twostage] lr_scheduler: mode=$LR_SCHEDULER_MODE step_size=$LR_STEP_SIZE milestones=${LR_MILESTONES:-<none>} gamma=$LR_GAMMA" | tee -a "$LOG_FILE"
echo "[twostage] stage1: prior_autotune: $PRIOR_AUTOTUNE prior_calibrate: $PRIOR_CALIBRATE prior_tune_use_target: $PRIOR_TUNE_USE_TARGET prior_tune_use_testing_loader: $PRIOR_TUNE_USE_TESTING_LOADER weakzone_ref_target: $USE_TARGET_FOR_WEAKZONE_REF train_rounds: $TRAIN_ROUNDS valid_rounds: $VALID_ROUNDS data_build_backend: $DATA_BUILD_BACKEND stage1_feat_backend: $STAGE1_FEAT_BACKEND data_n_jobs: $DATA_N_JOBS umap_seeded: $UMAP_SEEDED umap_n_jobs: $UMAP_N_JOBS hdbscan_core_dist_n_jobs: $HDBSCAN_CORE_DIST_N_JOBS" | tee -a "$LOG_FILE"
echo "[twostage] train_pool_count: $TRAIN_POOL_COUNT train_pool_seed_stride: $TRAIN_POOL_SEED_STRIDE pool_cycle_epochs: $POOL_CYCLE_EPOCHS pool_warmup_epochs: $POOL_WARMUP_EPOCHS" | tee -a "$LOG_FILE"
echo "[twostage] gate_bias_init: $GATE_BIAS_INIT gate_attn_bias_init: $GATE_ATTN_BIAS_INIT quality_floor: $QUALITY_FLOOR quality_conf_weight: $QUALITY_CONF_WEIGHT quality_margin_weight: $QUALITY_MARGIN_WEIGHT prior_suppress_floor: $PRIOR_SUPPRESS_FLOOR attn_suppress_floor: $ATTN_SUPPRESS_FLOOR g_attn_floor: $G_ATTN_FLOOR" | tee -a "$LOG_FILE"
echo "[twostage] g_prior_cap: $G_PRIOR_CAP g_attn_cap: $G_ATTN_CAP" | tee -a "$LOG_FILE"
echo "[twostage] rcvg: enable=$ENABLE_RCVG cutoff=$RCVG_CUTOFF temp=$RCVG_TEMP max_suppress=$RCVG_MAX_SUPPRESS min_keep=$RCVG_MIN_KEEP" | tee -a "$LOG_FILE"
echo "[twostage] anchor_loss_weight: $ANCHOR_LOSS_WEIGHT attn_loss_weight: $ATTN_LOSS_WEIGHT label_smoothing: $LABEL_SMOOTHING best_mode_policy: $BEST_MODE_POLICY early_stop_patience: $EARLY_STOP_PATIENCE early_stop_min_delta: $EARLY_STOP_MIN_DELTA early_stop_min_epoch: $EARLY_STOP_MIN_EPOCH" | tee -a "$LOG_FILE"
echo "[twostage] checkpoint_select: $CHECKPOINT_SELECT joint_valid_weight: $JOINT_VALID_WEIGHT joint_mini_weight: $JOINT_MINI_WEIGHT targetmini_soft_guard: $TARGETMINI_SOFT_GUARD targetmini_loss_guard: $TARGETMINI_LOSS_GUARD targetmini_acc_guard: $TARGETMINI_ACC_GUARD" | tee -a "$LOG_FILE"
echo "[twostage] pair_sampler: enable=$PAIR_SAMPLER_ENABLE pairs=$PAIR_SAMPLER_PAIRS directed_pairs=$PAIR_SAMPLER_DIRECTED_PAIRS hard_q=$PAIR_SAMPLER_HARD_Q base_boost=$PAIR_SAMPLER_BASE_BOOST hard_boost=$PAIR_SAMPLER_HARD_BOOST cap=$PAIR_SAMPLER_WEIGHT_CAP score_mode=$PAIR_SAMPLER_SCORE_MODE refresh_epochs=$PAIR_SAMPLER_REFRESH_EPOCHS" | tee -a "$LOG_FILE"

resolve_train_test_dirs() {
  local root="$1"
  local train_dir=""
  local test_dir=""

  if [[ -d "$root/train" && -d "$root/test" ]]; then
    train_dir="$root/train"
    test_dir="$root/test"
  else
    # Pick subdirs by txt-file count: largest => train, second => test.
    mapfile -t dir_lines < <(
      find "$root" -maxdepth 1 -mindepth 1 -type d -print0 \
        | xargs -0 -I{} sh -c 'c=$(find "{}" -maxdepth 1 -type f -name "*.txt" | wc -l); printf "%s\t%s\n" "$c" "{}"' \
        | sort -rn -k1,1
    )
    if [[ "${#dir_lines[@]}" -ge 2 ]]; then
      train_dir="$(echo "${dir_lines[0]}" | awk -F'\t' '{print $2}')"
      test_dir="$(echo "${dir_lines[1]}" | awk -F'\t' '{print $2}')"
    fi
  fi

  if [[ -z "$train_dir" || -z "$test_dir" ]]; then
    return 1
  fi
  echo "$train_dir"$'\n'"$test_dir"
  return 0
}

if [[ "$FORCE_BUILD_PRIORS" == "1" || ! -f "artifacts/priors/meta.json" ]]; then
  echo "[twostage] Stage1 build priors..." | tee -a "$LOG_FILE"
  STAGE1_ARGS=(
    --seed "$SEED"
    --strict_quality_gate "$STRICT_STAGE1_GATE"
    --use_valid_for_prior_fit "$USE_VALID_FOR_PRIOR_FIT"
    --use_valid_for_robust_stats "$USE_VALID_FOR_ROBUST_STATS"
    --prior_autotune "$PRIOR_AUTOTUNE"
    --prior_calibrate "$PRIOR_CALIBRATE"
    --prior_tune_use_target "$PRIOR_TUNE_USE_TARGET"
    --prior_tune_use_testing_loader "$PRIOR_TUNE_USE_TESTING_LOADER"
    --use_target_for_weakzone_ref "$USE_TARGET_FOR_WEAKZONE_REF"
    --train_rounds "$TRAIN_ROUNDS"
    --valid_rounds "$VALID_ROUNDS"
    --train_pool_count "$TRAIN_POOL_COUNT"
    --train_pool_seed_stride "$TRAIN_POOL_SEED_STRIDE"
    --data_build_backend "$DATA_BUILD_BACKEND"
    --stage1_feat_backend "$STAGE1_FEAT_BACKEND"
    --data_n_jobs "$DATA_N_JOBS"
    --umap_seeded "$UMAP_SEEDED"
    --umap_n_jobs "$UMAP_N_JOBS"
    --hdbscan_core_dist_n_jobs "$HDBSCAN_CORE_DIST_N_JOBS"
  )
  if [[ "$FORCE_BUILD_PRIORS" == "1" ]]; then
    STAGE1_ARGS+=(--force)
  fi

  if [[ -n "$DATASET_VERSION_ROOT" ]]; then
    if ! resolved="$(resolve_train_test_dirs "$DATASET_VERSION_ROOT")"; then
      echo "[twostage] ERROR: unable to resolve train/test dirs under DATASET_VERSION_ROOT=$DATASET_VERSION_ROOT" | tee -a "$LOG_FILE"
      exit 3
    fi
    TRAIN_DIR="$(echo "$resolved" | sed -n '1p')"
    TEST_DIR="$(echo "$resolved" | sed -n '2p')"
    STAGE1_ARGS+=(--train_data_dir "$TRAIN_DIR" --test_data_dir "$TEST_DIR")
    echo "[twostage] stage1 dataset version root: $DATASET_VERSION_ROOT" | tee -a "$LOG_FILE"
    echo "[twostage] resolved train_data_dir: $TRAIN_DIR" | tee -a "$LOG_FILE"
    echo "[twostage] resolved test_data_dir: $TEST_DIR" | tee -a "$LOG_FILE"
  fi

  run_py_with_alloc_conf build_priors.py "${STAGE1_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"
  if [[ -f "logs/data_audit_latest.json" ]]; then
    echo "[twostage] data audit: $ROOT_DIR/logs/data_audit_latest.json" | tee -a "$LOG_FILE"
  fi
else
  echo "[twostage] Stage1 skipped (existing priors found). set FORCE_BUILD_PRIORS=1 to rebuild." | tee -a "$LOG_FILE"
fi

echo "[twostage] Stage2 train..." | tee -a "$LOG_FILE"
run_py_with_alloc_conf train.py \
  --cuda "$CUDA_ID" \
  --batch_size "$BATCH_SIZE" \
  --lr "$LR" \
  --lr_scheduler_mode "$LR_SCHEDULER_MODE" \
  --lr_step_size "$LR_STEP_SIZE" \
  --lr_milestones "$LR_MILESTONES" \
  --lr_gamma "$LR_GAMMA" \
  --num_workers "$NUM_WORKERS" \
  --num_layers "$NUM_LAYERS" \
  --ratio "$RATIO" \
  --ls "$LS" \
  --ss "$SS" \
  --dp "$DP" \
  --hard "$HARD" \
  --max_epoch "$MAX_EPOCH" \
  --train_pool_count "$TRAIN_POOL_COUNT" \
  --pool_cycle_epochs "$POOL_CYCLE_EPOCHS" \
  --pool_warmup_epochs "$POOL_WARMUP_EPOCHS" \
  --seed "$SEED" \
  --use_attention "$USE_ATTENTION" \
  --amp "$AMP" \
  --gate_bias_init "$GATE_BIAS_INIT" \
  --gate_attn_bias_init "$GATE_ATTN_BIAS_INIT" \
  --quality_floor "$QUALITY_FLOOR" \
  --quality_conf_weight "$QUALITY_CONF_WEIGHT" \
  --quality_margin_weight "$QUALITY_MARGIN_WEIGHT" \
  --prior_suppress_floor "$PRIOR_SUPPRESS_FLOOR" \
  --attn_suppress_floor "$ATTN_SUPPRESS_FLOOR" \
  --g_attn_floor "$G_ATTN_FLOOR" \
  --g_prior_cap "$G_PRIOR_CAP" \
  --g_attn_cap "$G_ATTN_CAP" \
  --enable_rcvg "$ENABLE_RCVG" \
  --rcvg_cutoff "$RCVG_CUTOFF" \
  --rcvg_temp "$RCVG_TEMP" \
  --rcvg_max_suppress "$RCVG_MAX_SUPPRESS" \
  --rcvg_min_keep "$RCVG_MIN_KEEP" \
  --anchor_loss_weight "$ANCHOR_LOSS_WEIGHT" \
  --attn_loss_weight "$ATTN_LOSS_WEIGHT" \
  --label_smoothing "$LABEL_SMOOTHING" \
  --best_mode_policy "$BEST_MODE_POLICY" \
  --grad_clip "$GRAD_CLIP" \
  --nonfinite_policy "$NONFINITE_POLICY" \
  --early_stop_patience "$EARLY_STOP_PATIENCE" \
  --early_stop_min_delta "$EARLY_STOP_MIN_DELTA" \
  --early_stop_min_epoch "$EARLY_STOP_MIN_EPOCH" \
  --checkpoint_select "$CHECKPOINT_SELECT" \
  --joint_valid_weight "$JOINT_VALID_WEIGHT" \
  --joint_mini_weight "$JOINT_MINI_WEIGHT" \
  --targetmini_soft_guard "$TARGETMINI_SOFT_GUARD" \
  --targetmini_loss_guard "$TARGETMINI_LOSS_GUARD" \
  --targetmini_acc_guard "$TARGETMINI_ACC_GUARD" \
  --fused_prefer_enable "$FUSED_PREFER_ENABLE" \
  --fused_prefer_loss_tol "$FUSED_PREFER_LOSS_TOL" \
  --fused_prefer_acc_tol "$FUSED_PREFER_ACC_TOL" \
  --pair_sampler_enable "$PAIR_SAMPLER_ENABLE" \
  --pair_sampler_pairs "$PAIR_SAMPLER_PAIRS" \
  --pair_sampler_directed_pairs "$PAIR_SAMPLER_DIRECTED_PAIRS" \
  --pair_sampler_hard_q "$PAIR_SAMPLER_HARD_Q" \
  --pair_sampler_base_boost "$PAIR_SAMPLER_BASE_BOOST" \
  --pair_sampler_hard_boost "$PAIR_SAMPLER_HARD_BOOST" \
  --pair_sampler_weight_cap "$PAIR_SAMPLER_WEIGHT_CAP" \
  --pair_sampler_score_mode "$PAIR_SAMPLER_SCORE_MODE" \
  --pair_sampler_refresh_epochs "$PAIR_SAMPLER_REFRESH_EPOCHS" \
  2>&1 | tee -a "$LOG_FILE"

BEST_CKPT="$(ls -t saved_models/*_mloss.pth 2>/dev/null | head -n 1 || true)"
if [[ -z "$BEST_CKPT" ]]; then
  echo "[twostage] ERROR: best checkpoint (*_mloss.pth) not found." | tee -a "$LOG_FILE"
  exit 2
fi

echo "[twostage] eval best checkpoint: $BEST_CKPT" | tee -a "$LOG_FILE"
run_py_with_alloc_conf eval.py \
  --ckpt "$BEST_CKPT" \
  --cuda "$CUDA_ID" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --num_layers "$NUM_LAYERS" \
  --ratio "$RATIO" \
  --ls "$LS" \
  --ss "$SS" \
  --dp "$DP" \
  --seed "$SEED" \
  --use_attention "$USE_ATTENTION" \
  --amp "$AMP" \
  --gate_bias_init "$GATE_BIAS_INIT" \
  --gate_attn_bias_init "$GATE_ATTN_BIAS_INIT" \
  --quality_floor "$QUALITY_FLOOR" \
  --quality_conf_weight "$QUALITY_CONF_WEIGHT" \
  --quality_margin_weight "$QUALITY_MARGIN_WEIGHT" \
  --prior_suppress_floor "$PRIOR_SUPPRESS_FLOOR" \
  --attn_suppress_floor "$ATTN_SUPPRESS_FLOOR" \
  --g_attn_floor "$G_ATTN_FLOOR" \
  --g_prior_cap "$G_PRIOR_CAP" \
  --g_attn_cap "$G_ATTN_CAP" \
  --enable_rcvg "$ENABLE_RCVG" \
  --rcvg_cutoff "$RCVG_CUTOFF" \
  --rcvg_temp "$RCVG_TEMP" \
  --rcvg_max_suppress "$RCVG_MAX_SUPPRESS" \
  --rcvg_min_keep "$RCVG_MIN_KEEP" \
  2>&1 | tee -a "$LOG_FILE"

echo "[twostage] done: $(date '+%F %T')" | tee -a "$LOG_FILE"
