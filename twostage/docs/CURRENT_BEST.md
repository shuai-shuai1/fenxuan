# Current Best Two-Stage Mainline

## Basic Info
- Experiment time: `2026-04-11 14:37`
- Status: **current best two-stage mainline run**
- Protocol: `baseline-source-aligned`
- Artifacts:
  - `TSF_51KS5_128D24L2R5dp_PosAll80Hr_0411_14-37_final_report.json`
  - `TSF_51KS5_128D24L2R5dp_PosAll80Hr_0411_14-37_mloss_eval_report.json`
  - `data_audit_20260411_125827.json`
  - `twostage_2026-04-11_14-37-19.log`

## Stage1 Config (Frozen Mainline)
- `TRAIN_POOL_COUNT=8`
- `TRAIN_ROUNDS=2`
- `VALID_ROUNDS=2`
- `PRIOR_TUNE_USE_TESTING_LOADER=1`
- `DATA_BUILD_BACKEND=loky`
- `STAGE1_FEAT_BACKEND=serial`
- Stage1 quality gate: `pass` (`failed_checks=[]`)

## Stage2 Config (Frozen Mainline)
- `CHECKPOINT_SELECT=mini_loss`
- `TARGETMINI_SOFT_GUARD=0`
- `BATCH_SIZE=24`
- `LR=-1`
- `MAX_EPOCH=100`
- `USE_ATTENTION=0`
- `BEST_MODE_POLICY=no_harm`
- `POOL_CYCLE_EPOCHS=2`
- `POOL_WARMUP_EPOCHS=0`
- `DATASET_VERSION_ROOT=""` (must stay empty)

## Final Results
- `best_infer_mode=fused`
- `best_epoch=64`
- active mode on all splits: `fused`

| Split | Acc | F1 | Loss |
|---|---:|---:|---:|
| valid | 97.763 | 97.767 | 0.059847 |
| testing_loader | 80.157 | 80.628 | 1.041296 |
| targetmini | 87.056 | 87.293 | 0.364023 |

## Comparison Notes
### vs 2026-04-11 previous stable two-stage
Reference (`valid 96.055/96.044/0.152030`, `testing 79.333/79.160/1.074367`, `targetmini 86.987/86.903/0.361230`)

- valid: `+1.708 Acc`, `+1.723 F1`, `-0.092183 Loss`
- testing_loader: `+0.824 Acc`, `+1.468 F1`, `-0.033071 Loss`
- targetmini: `+0.069 Acc`, `+0.390 F1`, `+0.002793 Loss` (tiny loss tradeoff)

### vs baseline
Reference (`valid 96.921/0.07866`, `testing 79.021/1.09560`, `targetmini 83.015/0.47432`)

- valid: `+0.842 Acc`, `-0.018813 Loss`
- testing_loader: `+1.136 Acc`, `-0.054304 Loss`
- targetmini: `+4.041 Acc`, `-0.110297 Loss`

## Why This Is Mainline
- This run is the first stable checkpoint where **fused is best and active on all three splits**.
- It is not only better than prior two-stage stable run, but also exceeds baseline on all three evaluation sets.
- Therefore this run is frozen as the default mainline reference for all future modifications.
