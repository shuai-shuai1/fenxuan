# fenxuan (2nd-EBDSC-main)

Two-stage sorting pipeline (Windows-first, Linux-compatible):

- Stage-1: `UMAP + HDBSCAN` -> soft priors
- Stage-2: baseline-like backbone + strict residual late fusion

## Protocol (Locked)

- `baseline` and `two-stage` both select best checkpoint by `valid3 Macro-F1` only.
- `targetmini` is final-report only:
  - never used for early stopping
  - never used for best-checkpoint selection
  - never used for threshold/model selection
- Final report always includes:
  - `valid1`, `valid2`, `valid3`, `targetmini`

## Training Artifacts (Baseline + Two-stage Aligned)

- New CLI option: `--artifact_every` (default `10`)
- Every `artifact_every` epochs:
  - export `valid3` confusion matrix to `saved_figs/`
  - refresh training curve (includes `train_loss`, `valid3_loss`, `valid3_macro_f1`, `valid3_acc`)
- At training end (best checkpoint by `valid3 macro_f1`):
  - export final confusion matrices for `valid1/valid2/valid3/targetmini`
- Unified metric reports:
  - `logs/<run_name>_history.json`
  - `logs/<run_name>_final_report.json`

## Prior Cache Schema

For each split (`train`, `valid`, `valid1`, `valid2`, `valid3`, `targetmini`):

- `<split>_priors.npy`: token-level priors, `float32 [N, L, 4]`
- `<split>_prior_vec.npy`: window prior vector, `float32 [N, 6]`
- `<split>_q.npy`: window quality/reliability vector, `float32 [N, 8]`

### `prior_vec` field order (`[N,6]`)

1. `p_conf`
2. `p_anom`
3. `n_clusters_norm`
4. `largest_cluster_ratio`
5. `prior_entropy`
6. `prior_margin`

### `q` field order (`[N,8]`, real Stage-1 semantics)

1. `all_noise_flag`
2. `fallback_umap_flag`
3. `fallback_hdb_flag`
4. `n_clusters_norm`
5. `largest_cluster_ratio`
6. `prior_entropy`
7. `prior_margin`
8. `boundary_ratio`

### Train-time gate input extension

`q_ext = concat(q, prior_masked_flag, prior_corrupted_flag)` -> `[N,10]`

- `q` remains real Stage-1 stats.
- perturbation status is injected by explicit flags only.

## Strict Residual Fusion

`model_soft_fusion.py` implements:

`logits = logits_main + g * delta_prior`

- `logits_main` fixed as `[B, L, C]`
- `delta_prior` explicitly expanded to same shape `[B, L, C]` before addition
- no implicit broadcast for residual add
- force-zero gate path verifies strict degradation to baseline main branch

## Dynamic `n_clusters_norm` Denominator

`n_clusters_norm = min(n_clusters / num_known_classes, 1.0)`

Priority:

1. runtime arg
2. prior/meta field
3. fallback default `12`

## Training Defaults (Conservative v1)

- complexity sampling ratio: `high/mid/low = 55/30/15`
- `prior_dropout_p = 0.15`
- `prior_corruption_p = 0.10`
- consistency loss on perturbed samples enabled
- backbone unchanged

## Main Entrypoints

### Baseline

```bash
python tcn_pos_all.py --cuda 0 --batch_size 6 --max_epoch 400 --plot_mode save_only
```

### Two-stage (audit windows + build priors + soft fusion)

```bash
# Linux helper
bash scripts/run_two_stage.sh

# Windows helper
powershell -ExecutionPolicy Bypass -File scripts/run_two_stage.ps1
```

or run Python scripts directly:

```bash
python audit_baseline_structure.py --cuda 0 --batch_size 6 --dump_windows artifacts/windows_fixed_full --with_priors --prior_out_dir artifacts/prior_cache --num_known_classes 12
python train_soft_fusion.py --cuda 0 --windows_dir artifacts/windows_fixed_full --prior_dir artifacts/prior_cache --batch_size 6 --complex_mix_ratio 55,30,15 --prior_dropout_p 0.15 --prior_corruption_p 0.10
```
