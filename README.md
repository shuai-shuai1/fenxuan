# 2nd-EBDSC-main

Unified workspace for:

- `baseline/`: upstream 2nd-EBDSC frozen at commit `49d38efea5201dcbd0950f86835f92a4935d9ad1` (read-only by contract)
- `two_stage/`: local two-stage implementation (Stage1 UMAP+HDBSCAN, Stage2 late fusion)
- `orchestrator/`: unified runner + protocol adapter
- `outputs/`: per-run provenance and stage logs

## Fact Layering (Must Distinguish)

### Upstream baseline source fact

- Upstream baseline best checkpoint selection is: `mini_test_loss(testing_loader_mini)` -> saves `*_mloss.pth`.
- In upstream baseline source, `testing_loader_mini` (target-mini) participates in training-time best selection.
- Upstream baseline source script does not natively emit unified `official final_report.json`.

### Current baseline-source-aligned project protocol

- For current paper-comparison protocol, orchestrator/report layer is locked to:
  - `aligned_protocol_best_by = mini_test_loss(testing_loader_mini)`
  - `targetmini participates in training-time best selection`
- Historical `unified_protocol_*` fields are retained only for compatibility and are non-default.

## Contracts (Manual/Optional)

- `orchestrator/baseline_contract.json`
- `orchestrator/protocol_contract.json`

Both contracts explicitly include:

- `baseline_source_best_by`
- `baseline_source_targetmini_role`
- `aligned_protocol_name`
- `aligned_protocol_best_by`
- `aligned_protocol_targetmini_role`
- `targetmini_usage_under_aligned_protocol`
- historical `unified_protocol_*` fields (non-default compatibility only)
- `note = source_fact_and_aligned_protocol_are_different_layers`

Optional manual check command:

```bash
python orchestrator/check_baseline_contract.py --contract orchestrator/baseline_contract.json --baseline_dir baseline
```

When manually invoked, the check enforces:

- baseline repo URL and commit pin
- clean git tracked worktree
- baseline runtime file SHA256 hashes

## Unified Runner

Linux (recommended):

```bash
bash orchestrator/run_unified.sh
```

PowerShell (optional):

```powershell
powershell -ExecutionPolicy Bypass -File orchestrator/run_unified.ps1 -Mode full
```

Python:

```bash
python orchestrator/run_unified_pipeline.py --mode full
```

`--mode` options:

- `full`: baseline reuse/train + run0 eval + run1 train + optional run2 + archive
- `preflight`: minimal path/cwd checks + two-stage lightweight preflight checks (no long training)

Long-run friendly runtime behavior:

- stage-level resume via `outputs/<run_id>/stage_status.json`
- phase logs: `baseline.log`, `run0_eval.log`, `run1_train.log`, `run2_train.log`
- fail-fast on any non-zero stage exit
- skip completed stages when `--resume 1` (default)

Each run writes:

- `outputs/<run_id>/run_provenance.json`
- `outputs/<run_id>/stage_status.json`
- stage logs in the same run folder
- `outputs/<run_id>/official/` (archived official reports)
- `outputs/<run_id>/aux/` (archived aux debug reports)

## Two-stage Official vs Debug Outputs

Inside `two_stage/logs/`:

- `*_final_report.json`: official report payload
- `*_aux_debug.json`: diagnostics only (`g_mean`, `main_only`, `fused_minus_main`, `phase_a_gate`, `deploy_decision`)

Under baseline-source-aligned protocol, `testing_loader_mini` participates in training-time best selection.
