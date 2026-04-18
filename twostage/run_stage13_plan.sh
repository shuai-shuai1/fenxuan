#!/usr/bin/env bash
set -euo pipefail

# Formal single-run experiment:
# Stage1 uses confirmed C config -> guarded check -> Stage2 stable training mouth.
# This script focuses on experiment orchestration/protection only (no algorithm changes).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
PROJECT_ROOT="$(cd "$ROOT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
SEED="${SEED:-3407}"
CUDA_ID="${CUDA_ID:-0}"

# Keep dataset mouth aligned with 2026-04-11 stable run: root default only.
DATASET_VERSION_ROOT="${DATASET_VERSION_ROOT:-}"
ROOT_TRAIN_DIR="${ROOT_TRAIN_DIR:-$PROJECT_ROOT/train_data_dir}"
ROOT_TEST_DIR="${ROOT_TEST_DIR:-$PROJECT_ROOT/test_data_dir}"
ENFORCE_DATASET_FINGERPRINT="${ENFORCE_DATASET_FINGERPRINT:-1}"
EXPECTED_ROOT_TRAIN_ROWS="${EXPECTED_ROOT_TRAIN_ROWS:-1687130}"
EXPECTED_ROOT_TEST_ROWS="${EXPECTED_ROOT_TEST_ROWS:-5340711}"

# Stage1 fixed C config.
STRICT_STAGE1_GATE=1
USE_VALID_FOR_PRIOR_FIT=1
USE_VALID_FOR_ROBUST_STATS=1
PRIOR_AUTOTUNE=1
PRIOR_CALIBRATE=1
PRIOR_TUNE_USE_TARGET=1
PRIOR_TUNE_USE_TESTING_LOADER=1
USE_TARGET_FOR_WEAKZONE_REF=1
TRAIN_POOL_COUNT=5
TRAIN_ROUNDS=2
VALID_ROUNDS=2
TRAIN_POOL_SEED_STRIDE=1000
DATA_BUILD_BACKEND=loky
STAGE1_FEAT_BACKEND=serial
DATA_N_JOBS="${DATA_N_JOBS:-20}"
UMAP_N_JOBS="${UMAP_N_JOBS:-20}"
HDBSCAN_CORE_DIST_N_JOBS="${HDBSCAN_CORE_DIST_N_JOBS:-20}"

# Stage2 stable training mouth (unchanged mainline policy).
CHECKPOINT_SELECT=mini_loss
TARGETMINI_SOFT_GUARD=0
BATCH_SIZE=24
LR=-1
MAX_EPOCH=100
USE_ATTENTION=0
BEST_MODE_POLICY=no_harm
POOL_CYCLE_EPOCHS=4
POOL_WARMUP_EPOCHS=0
NUM_WORKERS="${NUM_WORKERS:-8}"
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
ANCHOR_LOSS_WEIGHT="${ANCHOR_LOSS_WEIGHT:-0.7}"
ATTN_LOSS_WEIGHT="${ATTN_LOSS_WEIGHT:-0.05}"
LABEL_SMOOTHING="${LABEL_SMOOTHING:-0.02}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-20}"
EARLY_STOP_MIN_DELTA="${EARLY_STOP_MIN_DELTA:-0.0001}"
EARLY_STOP_MIN_EPOCH="${EARLY_STOP_MIN_EPOCH:-25}"

# Stage1 pre-guard (internal warning lines).
STAGE1_WARN_TOP1_MAX="${STAGE1_WARN_TOP1_MAX:-0.38}"
STAGE1_MINI_CONF_MIN="${STAGE1_MINI_CONF_MIN:-0.35}"
STAGE1_TARGET_CONF_MIN="${STAGE1_TARGET_CONF_MIN:-0.35}"
STAGE1_MINI_ENT_MAX="${STAGE1_MINI_ENT_MAX:-0.72}"
STAGE1_TARGET_ENT_MAX="${STAGE1_TARGET_ENT_MAX:-0.72}"

# Post-train regression gate vs 2026-04-11 stable run.
MIN_VALID_ACC="${MIN_VALID_ACC:-95.90}"
MIN_TEST_ACC="${MIN_TEST_ACC:-79.00}"
MIN_TARGET_ACC="${MIN_TARGET_ACC:-86.50}"
MAX_VALID_LOSS="${MAX_VALID_LOSS:-0.17}"
MAX_TEST_LOSS="${MAX_TEST_LOSS:-1.10}"
MAX_TARGET_LOSS="${MAX_TARGET_LOSS:-0.39}"

TS="$(date +%F_%H-%M-%S)"
OUT_ROOT="artifacts/experiments/stage2_from_C_${TS}"
mkdir -p "$OUT_ROOT"

echo "[stage2_from_C] start: $(date '+%F %T')"
echo "[stage2_from_C] out: $OUT_ROOT"
echo "[stage2_from_C] train_dir: $ROOT_TRAIN_DIR"
echo "[stage2_from_C] test_dir: $ROOT_TEST_DIR"

if [[ -n "$DATASET_VERSION_ROOT" ]]; then
  echo "[stage2_from_C] ERROR: DATASET_VERSION_ROOT must stay empty for this run mouth."
  echo "[stage2_from_C] got DATASET_VERSION_ROOT=$DATASET_VERSION_ROOT"
  exit 3
fi

if [[ ! -d "$ROOT_TRAIN_DIR" || ! -d "$ROOT_TEST_DIR" ]]; then
  echo "[stage2_from_C] default dataset dirs not found, trying auto-resolve under project root..."
  resolved="$("$PYTHON_BIN" - "$PROJECT_ROOT" "$EXPECTED_ROOT_TRAIN_ROWS" "$EXPECTED_ROOT_TEST_ROWS" <<'PY'
import sys
from pathlib import Path

project_root = Path(sys.argv[1])
expected_train = int(float(sys.argv[2]))
expected_test = int(float(sys.argv[3]))

def count_rows(d: Path) -> int:
    total = 0
    for p in sorted(d.glob("*.txt")):
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for _ in f:
                total += 1
    return total

cands = []
for d in project_root.iterdir():
    if not d.is_dir():
        continue
    txt_cnt = len(list(d.glob("*.txt")))
    if txt_cnt <= 0:
        continue
    rows = count_rows(d)
    cands.append((d, rows))

if len(cands) < 2:
    print("")
    sys.exit(0)

train_best = min(cands, key=lambda x: abs(x[1] - expected_train))
test_best = min(cands, key=lambda x: abs(x[1] - expected_test))
if train_best[0] == test_best[0]:
    cands_sorted = sorted(cands, key=lambda x: x[1], reverse=True)
    train_best = cands_sorted[-1]
    test_best = cands_sorted[0]

print(str(train_best[0]))
print(str(test_best[0]))
PY
)"
  ROOT_TRAIN_DIR="$(echo "$resolved" | sed -n '1p')"
  ROOT_TEST_DIR="$(echo "$resolved" | sed -n '2p')"
  echo "[stage2_from_C] auto-resolved train_dir: $ROOT_TRAIN_DIR"
  echo "[stage2_from_C] auto-resolved test_dir: $ROOT_TEST_DIR"
fi

if [[ ! -d "$ROOT_TRAIN_DIR" || ! -d "$ROOT_TEST_DIR" ]]; then
  echo "[stage2_from_C] ERROR: dataset dirs not found after auto-resolve."
  echo "  train: $ROOT_TRAIN_DIR"
  echo "  test:  $ROOT_TEST_DIR"
  exit 3
fi

if [[ "$ENFORCE_DATASET_FINGERPRINT" == "1" ]]; then
  echo "[stage2_from_C] dataset fingerprint check..."
  "$PYTHON_BIN" - "$ROOT_TRAIN_DIR" "$ROOT_TEST_DIR" "$EXPECTED_ROOT_TRAIN_ROWS" "$EXPECTED_ROOT_TEST_ROWS" <<'PY'
import sys
from pathlib import Path

train_dir = Path(sys.argv[1])
test_dir = Path(sys.argv[2])
expected_train = int(float(sys.argv[3]))
expected_test = int(float(sys.argv[4]))

def count_rows(d: Path) -> int:
    total = 0
    for p in sorted(d.glob("*.txt")):
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for _ in f:
                total += 1
    return total

train_rows = count_rows(train_dir)
test_rows = count_rows(test_dir)
print(f"[stage2_from_C] dataset rows: train={train_rows}, test={test_rows}")
print(f"[stage2_from_C] expected rows: train={expected_train}, test={expected_test}")
if train_rows != expected_train:
    print("[stage2_from_C] ERROR: train row mismatch.")
    sys.exit(7)
if test_rows != expected_test:
    print("[stage2_from_C] ERROR: test row mismatch.")
    sys.exit(8)
print("[stage2_from_C] dataset fingerprint pass.")
PY
fi

echo "[stage2_from_C] Step1/4: build Stage1 priors with config C..."
"$PYTHON_BIN" build_priors.py \
  --seed "$SEED" \
  --force \
  --train_data_dir "$ROOT_TRAIN_DIR" \
  --test_data_dir "$ROOT_TEST_DIR" \
  --strict_quality_gate "$STRICT_STAGE1_GATE" \
  --use_valid_for_prior_fit "$USE_VALID_FOR_PRIOR_FIT" \
  --use_valid_for_robust_stats "$USE_VALID_FOR_ROBUST_STATS" \
  --prior_autotune "$PRIOR_AUTOTUNE" \
  --prior_calibrate "$PRIOR_CALIBRATE" \
  --prior_tune_use_target "$PRIOR_TUNE_USE_TARGET" \
  --prior_tune_use_testing_loader "$PRIOR_TUNE_USE_TESTING_LOADER" \
  --use_target_for_weakzone_ref "$USE_TARGET_FOR_WEAKZONE_REF" \
  --train_rounds "$TRAIN_ROUNDS" \
  --valid_rounds "$VALID_ROUNDS" \
  --train_pool_count "$TRAIN_POOL_COUNT" \
  --train_pool_seed_stride "$TRAIN_POOL_SEED_STRIDE" \
  --data_build_backend "$DATA_BUILD_BACKEND" \
  --stage1_feat_backend "$STAGE1_FEAT_BACKEND" \
  --data_n_jobs "$DATA_N_JOBS" \
  --umap_seeded 0 \
  --umap_n_jobs "$UMAP_N_JOBS" \
  --hdbscan_core_dist_n_jobs "$HDBSCAN_CORE_DIST_N_JOBS" \
  2>&1 | tee "$OUT_ROOT/stage1_build.log"

cp logs/data_audit_latest.json "$OUT_ROOT/data_audit_latest.json"
cp artifacts/priors/meta.json "$OUT_ROOT/meta.json" || true
cp artifacts/priors/prior_cache_meta.json "$OUT_ROOT/prior_cache_meta.json" || true
cp artifacts/windows/split_meta.json "$OUT_ROOT/split_meta.json" || true

echo "[stage2_from_C] Step2/4: Stage1 pre-guard..."
"$PYTHON_BIN" - "$OUT_ROOT/data_audit_latest.json" "$OUT_ROOT/stage1_guard.txt" \
  "$STAGE1_WARN_TOP1_MAX" "$STAGE1_MINI_CONF_MIN" "$STAGE1_TARGET_CONF_MIN" \
  "$STAGE1_MINI_ENT_MAX" "$STAGE1_TARGET_ENT_MAX" <<'PY'
import json
import sys
from pathlib import Path

audit = Path(sys.argv[1])
out = Path(sys.argv[2])
top1_max = float(sys.argv[3])
mini_conf_min = float(sys.argv[4])
target_conf_min = float(sys.argv[5])
mini_ent_max = float(sys.argv[6])
target_ent_max = float(sys.argv[7])

j = json.loads(audit.read_text(encoding="utf-8"))
gate = j.get("stage1_quality_gate", {})
mode = j.get("stage1_mode_collapse", {})
q = j.get("stage1_prior_quality", {})

failed_checks = gate.get("failed_checks", []) or []
gate_pass = bool(gate.get("pass", False))

mini_top1 = float(mode.get("testing_loader_mini", {}).get("top1_share", 1.0))
target_top1 = float(mode.get("targetmini", {}).get("top1_share", 1.0))

mini_conf = float(q.get("testing_loader_mini", {}).get("prior_confidence", {}).get("mean", 0.0))
target_conf = float(q.get("targetmini", {}).get("prior_confidence", {}).get("mean", 0.0))
mini_ent = float(q.get("testing_loader_mini", {}).get("prior_entropy", {}).get("mean", 1.0))
target_ent = float(q.get("targetmini", {}).get("prior_entropy", {}).get("mean", 1.0))
mini_margin = float(q.get("testing_loader_mini", {}).get("prior_margin", {}).get("mean", 0.0))
target_margin = float(q.get("targetmini", {}).get("prior_margin", {}).get("mean", 0.0))

checks = {
    "stage1_quality_gate_pass": gate_pass,
    "failed_checks_empty": len(failed_checks) == 0,
    "mini_top1_warnline": mini_top1 <= top1_max,
    "target_top1_warnline": target_top1 <= top1_max,
    "mini_conf_min": mini_conf >= mini_conf_min,
    "target_conf_min": target_conf >= target_conf_min,
    "mini_entropy_max": mini_ent <= mini_ent_max,
    "target_entropy_max": target_ent <= target_ent_max,
}
ok = all(checks.values())

lines = [
    "stage1_guard",
    f"stage1_quality_gate_pass={gate_pass}",
    f"failed_checks={failed_checks}",
    f"mini_top1_share={mini_top1:.6f} (max={top1_max:.6f})",
    f"target_top1_share={target_top1:.6f} (max={top1_max:.6f})",
    f"mini_conf_mean={mini_conf:.6f} (min={mini_conf_min:.6f})",
    f"target_conf_mean={target_conf:.6f} (min={target_conf_min:.6f})",
    f"mini_entropy_mean={mini_ent:.6f} (max={mini_ent_max:.6f})",
    f"target_entropy_mean={target_ent:.6f} (max={target_ent_max:.6f})",
    f"mini_margin_mean={mini_margin:.6f}",
    f"target_margin_mean={target_margin:.6f}",
    f"checks={checks}",
    f"pass={ok}",
]
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
if not ok:
    sys.exit(20)
PY

echo "[stage2_from_C] Step3/4: Stage2 train+eval..."
DATASET_VERSION_ROOT="" \
FORCE_BUILD_PRIORS=0 \
CHECKPOINT_SELECT="$CHECKPOINT_SELECT" \
TARGETMINI_SOFT_GUARD="$TARGETMINI_SOFT_GUARD" \
TRAIN_POOL_COUNT="$TRAIN_POOL_COUNT" \
POOL_CYCLE_EPOCHS="$POOL_CYCLE_EPOCHS" \
POOL_WARMUP_EPOCHS="$POOL_WARMUP_EPOCHS" \
BATCH_SIZE="$BATCH_SIZE" \
LR="$LR" \
MAX_EPOCH="$MAX_EPOCH" \
SEED="$SEED" \
CUDA_ID="$CUDA_ID" \
NUM_WORKERS="$NUM_WORKERS" \
USE_ATTENTION="$USE_ATTENTION" \
AMP="$AMP" \
GRAD_CLIP="$GRAD_CLIP" \
NONFINITE_POLICY="$NONFINITE_POLICY" \
GATE_BIAS_INIT="$GATE_BIAS_INIT" \
GATE_ATTN_BIAS_INIT="$GATE_ATTN_BIAS_INIT" \
QUALITY_FLOOR="$QUALITY_FLOOR" \
QUALITY_CONF_WEIGHT="$QUALITY_CONF_WEIGHT" \
QUALITY_MARGIN_WEIGHT="$QUALITY_MARGIN_WEIGHT" \
PRIOR_SUPPRESS_FLOOR="$PRIOR_SUPPRESS_FLOOR" \
ATTN_SUPPRESS_FLOOR="$ATTN_SUPPRESS_FLOOR" \
G_ATTN_FLOOR="$G_ATTN_FLOOR" \
G_PRIOR_CAP="$G_PRIOR_CAP" \
G_ATTN_CAP="$G_ATTN_CAP" \
ANCHOR_LOSS_WEIGHT="$ANCHOR_LOSS_WEIGHT" \
ATTN_LOSS_WEIGHT="$ATTN_LOSS_WEIGHT" \
LABEL_SMOOTHING="$LABEL_SMOOTHING" \
BEST_MODE_POLICY="$BEST_MODE_POLICY" \
EARLY_STOP_PATIENCE="$EARLY_STOP_PATIENCE" \
EARLY_STOP_MIN_DELTA="$EARLY_STOP_MIN_DELTA" \
EARLY_STOP_MIN_EPOCH="$EARLY_STOP_MIN_EPOCH" \
STRICT_STAGE1_GATE="$STRICT_STAGE1_GATE" \
USE_VALID_FOR_PRIOR_FIT="$USE_VALID_FOR_PRIOR_FIT" \
USE_VALID_FOR_ROBUST_STATS="$USE_VALID_FOR_ROBUST_STATS" \
PRIOR_AUTOTUNE="$PRIOR_AUTOTUNE" \
PRIOR_CALIBRATE="$PRIOR_CALIBRATE" \
PRIOR_TUNE_USE_TARGET="$PRIOR_TUNE_USE_TARGET" \
PRIOR_TUNE_USE_TESTING_LOADER="$PRIOR_TUNE_USE_TESTING_LOADER" \
TRAIN_ROUNDS="$TRAIN_ROUNDS" \
VALID_ROUNDS="$VALID_ROUNDS" \
USE_TARGET_FOR_WEAKZONE_REF="$USE_TARGET_FOR_WEAKZONE_REF" \
TRAIN_POOL_SEED_STRIDE="$TRAIN_POOL_SEED_STRIDE" \
DATA_BUILD_BACKEND="$DATA_BUILD_BACKEND" \
STAGE1_FEAT_BACKEND="$STAGE1_FEAT_BACKEND" \
DATA_N_JOBS="$DATA_N_JOBS" \
UMAP_N_JOBS="$UMAP_N_JOBS" \
HDBSCAN_CORE_DIST_N_JOBS="$HDBSCAN_CORE_DIST_N_JOBS" \
bash ./run.sh 2>&1 | tee "$OUT_ROOT/stage2_run.log"

latest_log="$(ls -t logs/twostage_*.log 2>/dev/null | head -n 1 || true)"
latest_final="$(ls -t saved_models/*_final_report.json 2>/dev/null | head -n 1 || true)"
if [[ -z "$latest_final" ]]; then
  echo "[stage2_from_C] ERROR: final_report not found after training."
  exit 12
fi
if [[ -n "$latest_log" ]]; then
  cp "$latest_log" "$OUT_ROOT/twostage.log"
fi
cp "$latest_final" "$OUT_ROOT/final_report.json"
cp logs/data_audit_latest.json "$OUT_ROOT/data_audit_latest.json" || true

echo "[stage2_from_C] Step4/4: regression guard..."
set +e
"$PYTHON_BIN" - "$OUT_ROOT/final_report.json" "$OUT_ROOT/regression_guard.txt" \
  "$MIN_VALID_ACC" "$MIN_TEST_ACC" "$MIN_TARGET_ACC" \
  "$MAX_VALID_LOSS" "$MAX_TEST_LOSS" "$MAX_TARGET_LOSS" <<'PY'
import json
import sys
from pathlib import Path

final_path = Path(sys.argv[1])
out = Path(sys.argv[2])
min_valid_acc = float(sys.argv[3]); min_test_acc = float(sys.argv[4]); min_target_acc = float(sys.argv[5])
max_valid_loss = float(sys.argv[6]); max_test_loss = float(sys.argv[7]); max_target_loss = float(sys.argv[8])

if not final_path.exists():
    out.write_text("final_report_missing\n", encoding="utf-8")
    print("final_report_missing")
    sys.exit(30)

r = json.loads(final_path.read_text(encoding="utf-8"))
ev = r.get("eval", {})
cur = {
    "valid_acc": float(ev.get("valid", {}).get("acc", 0.0)) * 100.0,
    "valid_loss": float(ev.get("valid", {}).get("loss", 1e9)),
    "test_acc": float(ev.get("testing_loader", {}).get("acc", 0.0)) * 100.0,
    "test_loss": float(ev.get("testing_loader", {}).get("loss", 1e9)),
    "target_acc": float(ev.get("targetmini", {}).get("acc", 0.0)) * 100.0,
    "target_loss": float(ev.get("targetmini", {}).get("loss", 1e9)),
}
checks = {
    "valid_acc_floor": cur["valid_acc"] >= min_valid_acc,
    "test_acc_floor": cur["test_acc"] >= min_test_acc,
    "target_acc_floor": cur["target_acc"] >= min_target_acc,
    "valid_loss_cap": cur["valid_loss"] <= max_valid_loss,
    "test_loss_cap": cur["test_loss"] <= max_test_loss,
    "target_loss_cap": cur["target_loss"] <= max_target_loss,
}
ok = all(checks.values())

lines = [
    "regression_guard",
    f"current={cur}",
    (
        "thresholds={"
        f"'min_valid_acc': {min_valid_acc}, "
        f"'min_test_acc': {min_test_acc}, "
        f"'min_target_acc': {min_target_acc}, "
        f"'max_valid_loss': {max_valid_loss}, "
        f"'max_test_loss': {max_test_loss}, "
        f"'max_target_loss': {max_target_loss}"
        "}"
    ),
    f"checks={checks}",
    f"pass={ok}",
    f"best_infer_mode={r.get('best_infer_mode')}",
    f"best_epoch={r.get('best_epoch')}",
    f"final_epoch={r.get('final_epoch')}",
]
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
if not ok:
    sys.exit(40)
PY
REG_STATUS=$?
set -e

echo "[stage2_from_C] writing summary..."
"$PYTHON_BIN" - "$OUT_ROOT/data_audit_latest.json" "$OUT_ROOT/final_report.json" \
  "$OUT_ROOT/regression_guard.txt" "$OUT_ROOT/summary.txt" "$REG_STATUS" <<'PY'
import json
import sys
from pathlib import Path

audit_path = Path(sys.argv[1])
final_path = Path(sys.argv[2])
reg_path = Path(sys.argv[3])
out = Path(sys.argv[4])
reg_status = int(sys.argv[5])

stable = {
    "valid_acc": 96.055,
    "valid_loss": 0.152030,
    "test_acc": 79.333,
    "test_loss": 1.074367,
    "target_acc": 86.987,
    "target_loss": 0.361230,
}
baseline = {
    "valid_acc": 96.921,
    "valid_loss": 0.07866,
    "test_acc": 79.021,
    "test_loss": 1.09560,
    "target_acc": 83.015,
    "target_loss": 0.47432,
}

audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
final = json.loads(final_path.read_text(encoding="utf-8")) if final_path.exists() else {}
reg_txt = reg_path.read_text(encoding="utf-8") if reg_path.exists() else "regression_guard_missing"

q = audit.get("stage1_prior_quality", {})
m = audit.get("stage1_mode_collapse", {})
gate = audit.get("stage1_quality_gate", {})
ev = final.get("eval", {})

cur = {
    "valid_acc": float(ev.get("valid", {}).get("acc", 0.0)) * 100.0,
    "valid_loss": float(ev.get("valid", {}).get("loss", 0.0)),
    "valid_f1": float(ev.get("valid", {}).get("f1", 0.0)) * 100.0,
    "test_acc": float(ev.get("testing_loader", {}).get("acc", 0.0)) * 100.0,
    "test_loss": float(ev.get("testing_loader", {}).get("loss", 0.0)),
    "test_f1": float(ev.get("testing_loader", {}).get("f1", 0.0)) * 100.0,
    "target_acc": float(ev.get("targetmini", {}).get("acc", 0.0)) * 100.0,
    "target_loss": float(ev.get("targetmini", {}).get("loss", 0.0)),
    "target_f1": float(ev.get("targetmini", {}).get("f1", 0.0)) * 100.0,
}

def d(cur_v: float, ref_v: float) -> float:
    return cur_v - ref_v

lines = []
lines.append("summary")
lines.append("stage1_key_metrics:")
lines.append(f"  quality_gate_pass: {gate.get('pass')}")
lines.append(f"  failed_checks: {gate.get('failed_checks', [])}")
lines.append(f"  mini_top1_share: {float(m.get('testing_loader_mini', {}).get('top1_share', 0.0)):.6f}")
lines.append(f"  target_top1_share: {float(m.get('targetmini', {}).get('top1_share', 0.0)):.6f}")
lines.append(f"  mini_conf_mean: {float(q.get('testing_loader_mini', {}).get('prior_confidence', {}).get('mean', 0.0)):.6f}")
lines.append(f"  target_conf_mean: {float(q.get('targetmini', {}).get('prior_confidence', {}).get('mean', 0.0)):.6f}")
lines.append(f"  mini_entropy_mean: {float(q.get('testing_loader_mini', {}).get('prior_entropy', {}).get('mean', 0.0)):.6f}")
lines.append(f"  target_entropy_mean: {float(q.get('targetmini', {}).get('prior_entropy', {}).get('mean', 0.0)):.6f}")
lines.append("")
lines.append("stage2_eval:")
lines.append(f"  valid: acc={cur['valid_acc']:.3f}, f1={cur['valid_f1']:.3f}, loss={cur['valid_loss']:.6f}")
lines.append(f"  testing_loader: acc={cur['test_acc']:.3f}, f1={cur['test_f1']:.3f}, loss={cur['test_loss']:.6f}")
lines.append(f"  targetmini: acc={cur['target_acc']:.3f}, f1={cur['target_f1']:.3f}, loss={cur['target_loss']:.6f}")
lines.append("")
lines.append("delta_vs_2026_04_11_stable:")
lines.append(f"  valid: d_acc={d(cur['valid_acc'], stable['valid_acc']):+.3f}, d_loss={d(cur['valid_loss'], stable['valid_loss']):+.6f}")
lines.append(f"  testing_loader: d_acc={d(cur['test_acc'], stable['test_acc']):+.3f}, d_loss={d(cur['test_loss'], stable['test_loss']):+.6f}")
lines.append(f"  targetmini: d_acc={d(cur['target_acc'], stable['target_acc']):+.3f}, d_loss={d(cur['target_loss'], stable['target_loss']):+.6f}")
lines.append("")
lines.append("delta_vs_baseline:")
lines.append(f"  valid: d_acc={d(cur['valid_acc'], baseline['valid_acc']):+.3f}, d_loss={d(cur['valid_loss'], baseline['valid_loss']):+.6f}")
lines.append(f"  testing_loader: d_acc={d(cur['test_acc'], baseline['test_acc']):+.3f}, d_loss={d(cur['test_loss'], baseline['test_loss']):+.6f}")
lines.append(f"  targetmini: d_acc={d(cur['target_acc'], baseline['target_acc']):+.3f}, d_loss={d(cur['target_loss'], baseline['target_loss']):+.6f}")
lines.append("")
lines.append(f"regression_guard_pass: {reg_status == 0}")
lines.append("regression_guard_detail:")
for ln in reg_txt.strip().splitlines():
    lines.append(f"  {ln}")

out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
PY

echo "[stage2_from_C] done: $(date '+%F %T')"
echo "[stage2_from_C] artifacts: $OUT_ROOT"

if [[ "$REG_STATUS" -ne 0 ]]; then
  echo "[stage2_from_C] regression guard failed."
  exit "$REG_STATUS"
fi
