# Deprecated / Archived

本文件冻结的是 `2026-04-11 14:37` 的更早阶段主线，**已不再代表当前唯一 mainline**。

当前事实源请改为优先读取：
- `CURRENT_BEST.md`
- `PROJECT_CONTEXT.md`
- `EXPERIMENT_HISTORY.md`

保留以下内容仅用于历史回溯和 archive，不应用作当前主线指令。

---

# Mainline Freeze Policy

## Scope
This file defines what is frozen after the current best run (`2026-04-11 14:37`) and what can be explored only as side experiments.

## Frozen Mainline (Do Not Change Lightly)
- Mainline conclusion: `best_infer_mode=fused` is established.
- Pool protocol: `TRAIN_POOL_COUNT=8` with `POOL_CYCLE_EPOCHS=2` and `POOL_WARMUP_EPOCHS=0`.
- Stage1 combination that passed gate:
  - `TRAIN_ROUNDS=2`
  - `VALID_ROUNDS=2`
  - `PRIOR_TUNE_USE_TESTING_LOADER=1`
  - `DATA_BUILD_BACKEND=loky`
  - `STAGE1_FEAT_BACKEND=serial`
- Selection policy: `CHECKPOINT_SELECT=mini_loss`.
- Training base:
  - `BATCH_SIZE=24`
  - `MAX_EPOCH=100`
  - `LR=-1`
  - `USE_ATTENTION=0`
  - `BEST_MODE_POLICY=no_harm`
- Dataset protocol: `DATASET_VERSION_ROOT=""` (baseline-source-aligned, no dataset_versions mix-in).
- Correctness fixes must remain:
  - DOA recovery fix
  - fallback-derived metric recomputation consistency
  - attention default mouth consistency

## Allowed Side-Branch Exploration
- Targeted enhancement for hard confusion pairs.
- Narrow fusion-related sweep (small-range only).
- EMA / smoothing and confusion-diff outputs for paper quality.
- Small pool protocol tweaks **only as controlled comparison branches** (must not overwrite mainline).

## Not Recommended Now
- Rolling back to old mainline.
- Blindly increasing Stage1 strength without focused hypothesis.
- Blindly increasing pool count.
- Changing multiple core training protocol parameters in a single run.

## Operating Rule
Any change touching frozen items must be documented with:
1. reason,
2. expected gain,
3. rollback plan,
4. explicit comparison against `2026-04-11 14:37` mainline.
