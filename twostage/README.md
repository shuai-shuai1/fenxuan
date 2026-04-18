# twostage (minimal rebuild)

Method definition (fixed):
1. Stage1: UMAP + improved HDBSCAN builds soft priors.
2. Stage2: baseline-like ModernTCN backbone + prior-guided attention + late fusion.
3. Prior is rejectable: if unreliable, gate closes and model degrades toward main branch.

## One-command run

```bash
cd /root/fenxuan/2nd-EBDSC-main/twostage
bash run.sh
```

Common overrides:

```bash
CUDA_ID=0 BATCH_SIZE=44 MAX_EPOCH=100 NUM_WORKERS=8 FORCE_BUILD_PRIORS=1 bash run.sh
```

Outputs:
- logs: `twostage/logs/`
- checkpoints: `twostage/saved_models/`
- figures: `twostage/saved_figs/`
- windows: `twostage/artifacts/windows/`
- priors: `twostage/artifacts/priors/`
