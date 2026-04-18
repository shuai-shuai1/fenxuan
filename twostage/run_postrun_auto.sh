#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
WAIT_MODE="${WAIT_MODE:-1}"          # 1: wait current run done; 0: run immediately
POLL_SEC="${POLL_SEC:-20}"
RUN_LOG="${RUN_LOG:-}"
FINAL_REPORT="${FINAL_REPORT:-}"
DATA_AUDIT="${DATA_AUDIT:-$ROOT_DIR/logs/data_audit_latest.json}"
STABLE_REPORT="${STABLE_REPORT:-}"
STABLE_CKPT="${STABLE_CKPT:-}"
BATCH_SIZE="${BATCH_SIZE:-24}"
NUM_WORKERS="${NUM_WORKERS:-8}"
SEED="${SEED:-3407}"
CUDA_ID="${CUDA_ID:-0}"
AMP="${AMP:-auto}"
TOPK="${TOPK:-15}"
OUT_ROOT="${OUT_ROOT:-}"

if [[ -z "$RUN_LOG" ]]; then
  RUN_LOG="$(ls -t "$ROOT_DIR"/logs/twostage_*.log 2>/dev/null | head -n 1 || true)"
fi

if [[ "$WAIT_MODE" == "1" && -n "$RUN_LOG" ]]; then
  echo "[postrun] waiting for run to finish..."
  echo "[postrun] watching log: $RUN_LOG"
  while true; do
    if grep -q "\[twostage\] done:" "$RUN_LOG"; then
      echo "[postrun] detected run done mark."
      break
    fi
    if ! pgrep -f "python3 train.py|python train.py|bash ./run.sh|bash run.sh" >/dev/null 2>&1; then
      echo "[postrun] no train/run.sh process found, proceed with analysis."
      break
    fi
    sleep "$POLL_SEC"
  done
fi

echo "[postrun] start analysis..."
CMD=(
  "$PYTHON_BIN" "$ROOT_DIR/postrun_auto_analysis.py"
  --topk "$TOPK"
  --batch-size "$BATCH_SIZE"
  --num-workers "$NUM_WORKERS"
  --seed "$SEED"
  --cuda "$CUDA_ID"
  --amp "$AMP"
)

if [[ -n "$RUN_LOG" ]]; then
  CMD+=(--run-log "$RUN_LOG")
fi
if [[ -n "$FINAL_REPORT" ]]; then
  CMD+=(--final-report "$FINAL_REPORT")
fi
if [[ -n "$DATA_AUDIT" ]]; then
  CMD+=(--data-audit "$DATA_AUDIT")
fi
if [[ -n "$STABLE_REPORT" ]]; then
  CMD+=(--stable-report "$STABLE_REPORT")
fi
if [[ -n "$STABLE_CKPT" ]]; then
  CMD+=(--stable-ckpt "$STABLE_CKPT")
fi
if [[ -n "$OUT_ROOT" ]]; then
  CMD+=(--out-root "$OUT_ROOT")
fi

"${CMD[@]}"

ANALYSIS_DIR="$OUT_ROOT"
if [[ -z "$ANALYSIS_DIR" ]]; then
  ANALYSIS_DIR="$(ls -td "$ROOT_DIR"/artifacts/experiments/postrun_analysis_* 2>/dev/null | head -n 1 || true)"
fi

if [[ -n "$ANALYSIS_DIR" && -d "$ANALYSIS_DIR" ]]; then
  TAR_PATH="${ANALYSIS_DIR}.tar.gz"
  tar -czf "$TAR_PATH" -C "$(dirname "$ANALYSIS_DIR")" "$(basename "$ANALYSIS_DIR")"
  echo "[postrun] archived: $TAR_PATH"
  echo "[postrun] summary: $ANALYSIS_DIR/summary.txt"
else
  echo "[postrun] warning: analysis directory not found, skip archive."
fi

echo "[postrun] all done."
