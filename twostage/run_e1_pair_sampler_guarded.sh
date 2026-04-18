#!/usr/bin/env bash
set -euo pipefail

# E1 only (pair-focused sampler) on top of frozen current mainline.
# Guard policy:
# 1) valid_acc >= 97.60
# 2) valid_loss <= 0.070
# 3) best_infer_mode must stay fused
# 4) testing_loader/targetmini active_mode must stay fused

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

CUDA_ID="${CUDA_ID:-0}"
NUM_WORKERS="${NUM_WORKERS:-8}"
SEED="${SEED:-3407}"
FORCE_BUILD_PRIORS="${FORCE_BUILD_PRIORS:-0}"  # 0: reuse existing priors (recommended), 1: rebuild stage1

MIN_VALID_ACC="${MIN_VALID_ACC:-97.60}"
MAX_VALID_LOSS="${MAX_VALID_LOSS:-0.070}"

STABLE_REPORT="${STABLE_REPORT:-}"
STABLE_CKPT="${STABLE_CKPT:-}"
RUN_POST_ANALYSIS="${RUN_POST_ANALYSIS:-1}"
TOPK="${TOPK:-20}"

TS="$(date +%F_%H-%M-%S)"
OUT_ROOT="artifacts/experiments/e1_pair_sampler_${TS}"
mkdir -p "$OUT_ROOT"

echo "[e1] start: $(date '+%F %T')"
echo "[e1] out: $OUT_ROOT"
echo "[e1] force_build_priors: $FORCE_BUILD_PRIORS"

DATASET_VERSION_ROOT="" \
FORCE_BUILD_PRIORS="$FORCE_BUILD_PRIORS" \
CHECKPOINT_SELECT=mini_loss \
TARGETMINI_SOFT_GUARD=0 \
TRAIN_POOL_COUNT=8 \
POOL_CYCLE_EPOCHS=2 \
POOL_WARMUP_EPOCHS=0 \
TRAIN_ROUNDS=2 \
VALID_ROUNDS=2 \
PRIOR_TUNE_USE_TESTING_LOADER=1 \
DATA_BUILD_BACKEND=loky \
STAGE1_FEAT_BACKEND=serial \
BATCH_SIZE=24 \
LR=-1 \
MAX_EPOCH=100 \
USE_ATTENTION=0 \
BEST_MODE_POLICY=no_harm \
SEED="$SEED" \
CUDA_ID="$CUDA_ID" \
NUM_WORKERS="$NUM_WORKERS" \
PAIR_SAMPLER_ENABLE=1 \
PAIR_SAMPLER_PAIRS="2-9,3-4,7-10" \
PAIR_SAMPLER_DIRECTED_PAIRS="11-7,11-8" \
PAIR_SAMPLER_HARD_Q=0.22 \
PAIR_SAMPLER_BASE_BOOST=1.08 \
PAIR_SAMPLER_HARD_BOOST=1.40 \
PAIR_SAMPLER_WEIGHT_CAP=1.80 \
PAIR_SAMPLER_SCORE_MODE=auto \
PAIR_SAMPLER_REFRESH_EPOCHS=2 \
bash ./run.sh 2>&1 | tee "$OUT_ROOT/run.log"

LATEST_LOG="$(ls -t logs/twostage_*.log 2>/dev/null | head -n 1 || true)"
LATEST_FINAL="$(ls -t saved_models/*_final_report.json 2>/dev/null | head -n 1 || true)"
LATEST_EVAL="$(ls -t saved_models/*_mloss_eval_report.json 2>/dev/null | head -n 1 || true)"

if [[ -n "$LATEST_LOG" ]]; then cp "$LATEST_LOG" "$OUT_ROOT/twostage.log"; fi
if [[ -z "$LATEST_FINAL" ]]; then
  echo "[e1] ERROR: final_report not found."
  exit 12
fi
cp "$LATEST_FINAL" "$OUT_ROOT/final_report.json"
if [[ -n "$LATEST_EVAL" ]]; then cp "$LATEST_EVAL" "$OUT_ROOT/mloss_eval_report.json"; fi
cp logs/data_audit_latest.json "$OUT_ROOT/data_audit_latest.json" || true

echo "[e1] guard check: valid + fused..."
python3 - "$OUT_ROOT/final_report.json" "$OUT_ROOT/guard.txt" "$MIN_VALID_ACC" "$MAX_VALID_LOSS" <<'PY'
import json
import sys
from pathlib import Path

final = Path(sys.argv[1])
out = Path(sys.argv[2])
min_valid_acc = float(sys.argv[3])
max_valid_loss = float(sys.argv[4])

j = json.loads(final.read_text(encoding="utf-8"))
ev = j.get("eval", {})
v = ev.get("valid", {})
tst = ev.get("testing_loader", {})
tgt = ev.get("targetmini", {})

valid_acc = float(v.get("acc", 0.0)) * 100.0
valid_loss = float(v.get("loss", 1e9))
best_mode = str(j.get("best_infer_mode", "anchor"))
tst_mode = str(tst.get("active_mode", "anchor"))
tgt_mode = str(tgt.get("active_mode", "anchor"))

checks = {
    "valid_acc_floor": valid_acc >= min_valid_acc,
    "valid_loss_cap": valid_loss <= max_valid_loss,
    "best_infer_mode_fused": best_mode == "fused",
    "testing_active_fused": tst_mode == "fused",
    "targetmini_active_fused": tgt_mode == "fused",
}
ok = all(checks.values())
lines = [
    "e1_guard",
    f"valid_acc={valid_acc:.6f} (min={min_valid_acc:.6f})",
    f"valid_loss={valid_loss:.6f} (max={max_valid_loss:.6f})",
    f"best_infer_mode={best_mode}",
    f"testing_active_mode={tst_mode}",
    f"targetmini_active_mode={tgt_mode}",
    f"checks={checks}",
    f"pass={ok}",
]
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
if not ok:
    sys.exit(20)
PY

if [[ "$RUN_POST_ANALYSIS" == "1" ]]; then
  echo "[e1] post analysis..."
  EXTRA_ARGS=()
  if [[ -n "$STABLE_REPORT" ]]; then EXTRA_ARGS+=(--stable-report "$STABLE_REPORT"); fi
  if [[ -n "$STABLE_CKPT" ]]; then EXTRA_ARGS+=(--stable-ckpt "$STABLE_CKPT"); fi
  python3 postrun_auto_analysis.py \
    --final-report "$OUT_ROOT/final_report.json" \
    --data-audit "$OUT_ROOT/data_audit_latest.json" \
    --topk "$TOPK" \
    --batch-size 24 \
    --num-workers "$NUM_WORKERS" \
    --seed "$SEED" \
    --cuda "$CUDA_ID" \
    --amp auto \
    --out-root "$OUT_ROOT/postrun" \
    "${EXTRA_ARGS[@]}"
fi

echo "[e1] done: $(date '+%F %T')"
echo "[e1] artifacts: $OUT_ROOT"
