#!/usr/bin/env bash
set -euo pipefail

# Current best mainline config (2026-04-11 14:37).
# DO NOT MODIFY THIS SCRIPT WITHOUT EXPLICIT APPROVAL.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
PROJECT_ROOT="$(cd "$ROOT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CUDA_ID="${CUDA_ID:-0}"
NUM_WORKERS="${NUM_WORKERS:-8}"

if [[ -n "${DATASET_VERSION_ROOT:-}" ]]; then
  echo "[mainline] ERROR: DATASET_VERSION_ROOT must stay empty for current-best mainline."
  echo "[mainline] got: DATASET_VERSION_ROOT=${DATASET_VERSION_ROOT}"
  exit 2
fi

TS="$(date +%F_%H-%M-%S)"
OUT_ROOT="artifacts/experiments/current_best_mainline_${TS}"
mkdir -p "$OUT_ROOT"

echo "[mainline] start: $(date '+%F %T')"
echo "[mainline] out: $OUT_ROOT"
echo "[mainline] protocol: baseline-source-aligned"
echo "[mainline] Step1/3: run full frozen mainline (Stage1+Stage2 via run.sh)..."
DATASET_VERSION_ROOT="" \
FORCE_BUILD_PRIORS=1 \
CHECKPOINT_SELECT=mini_loss \
TARGETMINI_SOFT_GUARD=0 \
TRAIN_POOL_COUNT=8 \
POOL_CYCLE_EPOCHS=2 \
POOL_WARMUP_EPOCHS=0 \
BATCH_SIZE=24 \
LR=-1 \
MAX_EPOCH=100 \
SEED=3407 \
CUDA_ID="$CUDA_ID" \
NUM_WORKERS="$NUM_WORKERS" \
USE_ATTENTION=0 \
BEST_MODE_POLICY=no_harm \
AMP=auto \
GRAD_CLIP=0.5 \
NONFINITE_POLICY=skip \
GATE_BIAS_INIT=-1.2 \
GATE_ATTN_BIAS_INIT=-0.2 \
QUALITY_FLOOR=0.15 \
QUALITY_CONF_WEIGHT=0.6 \
QUALITY_MARGIN_WEIGHT=0.4 \
PRIOR_SUPPRESS_FLOOR=0.05 \
ATTN_SUPPRESS_FLOOR=0.30 \
G_ATTN_FLOOR=0.01 \
G_PRIOR_CAP=0.22 \
G_ATTN_CAP=0.25 \
ANCHOR_LOSS_WEIGHT=0.7 \
ATTN_LOSS_WEIGHT=0.05 \
LABEL_SMOOTHING=0.02 \
EARLY_STOP_PATIENCE=20 \
EARLY_STOP_MIN_DELTA=0.0001 \
EARLY_STOP_MIN_EPOCH=25 \
STRICT_STAGE1_GATE=1 \
USE_VALID_FOR_PRIOR_FIT=1 \
USE_VALID_FOR_ROBUST_STATS=1 \
PRIOR_AUTOTUNE=1 \
PRIOR_CALIBRATE=1 \
PRIOR_TUNE_USE_TARGET=1 \
PRIOR_TUNE_USE_TESTING_LOADER=1 \
TRAIN_ROUNDS=2 \
VALID_ROUNDS=2 \
USE_TARGET_FOR_WEAKZONE_REF=1 \
TRAIN_POOL_SEED_STRIDE=1000 \
DATA_BUILD_BACKEND=loky \
STAGE1_FEAT_BACKEND=serial \
DATA_N_JOBS=20 \
UMAP_N_JOBS=20 \
HDBSCAN_CORE_DIST_N_JOBS=20 \
bash ./run.sh 2>&1 | tee "$OUT_ROOT/mainline_run.log"

cp logs/data_audit_latest.json "$OUT_ROOT/data_audit_latest_post_run.json" || true
cp artifacts/priors/meta.json "$OUT_ROOT/meta.json" || true
cp artifacts/priors/prior_cache_meta.json "$OUT_ROOT/prior_cache_meta.json" || true

echo "[mainline] Step2/3: verify Stage1 gate pass..."
"$PYTHON_BIN" - "$OUT_ROOT/data_audit_latest_post_run.json" "$OUT_ROOT/stage1_guard.txt" <<'PY'
import json
import sys
from pathlib import Path

audit = Path(sys.argv[1])
out = Path(sys.argv[2])
j = json.loads(audit.read_text(encoding="utf-8"))
gate = j.get("stage1_quality_gate", {})
ok = bool(gate.get("pass", False)) and not (gate.get("failed_checks", []) or [])
lines = [
    "stage1_guard",
    f"pass={gate.get('pass')}",
    f"failed_checks={gate.get('failed_checks', [])}",
    f"warnings={gate.get('warnings', [])}",
    f"final_ok={ok}",
]
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
if not ok:
    sys.exit(20)
PY

echo "[mainline] Step3/3: collect outputs..."

LATEST_LOG="$(ls -t logs/twostage_*.log 2>/dev/null | head -n 1 || true)"
LATEST_FINAL="$(ls -t saved_models/*_final_report.json 2>/dev/null | head -n 1 || true)"
LATEST_EVAL="$(ls -t saved_models/*_mloss_eval_report.json 2>/dev/null | head -n 1 || true)"

if [[ -n "$LATEST_LOG" ]]; then cp "$LATEST_LOG" "$OUT_ROOT/twostage.log"; fi
if [[ -n "$LATEST_FINAL" ]]; then cp "$LATEST_FINAL" "$OUT_ROOT/final_report.json"; fi
if [[ -n "$LATEST_EVAL" ]]; then cp "$LATEST_EVAL" "$OUT_ROOT/mloss_eval_report.json"; fi
cp logs/data_audit_latest.json "$OUT_ROOT/data_audit_latest_post_stage2.json" || true

echo "[mainline] done: $(date '+%F %T')"
echo "[mainline] artifacts: $OUT_ROOT"
