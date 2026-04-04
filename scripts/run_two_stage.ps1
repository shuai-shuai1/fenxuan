param(
    [int]$CudaId = 0,
    [int]$BatchSize = 12,
    [int]$NumLayers = 24,
    [int]$Ratio = 2,
    [int]$Ls = 51,
    [int]$Ss = 5,
    [double]$Dp = 0.5,
    [int]$Hard = 80,
    [int]$MaxEpoch = 400,
    [string]$PlotMode = "save_only",
    [string]$WindowsDir = "artifacts/windows_fixed_full",
    [string]$PriorDir = "artifacts/prior_cache",
    [int]$PriorNJobs = 4,
    [int]$PriorChunkSize = 64,
    [string]$PriorBackend = "threading",
    [double]$PriorMaxUmapFallbackRatio = 0.01,
    [double]$PriorMaxHdbFallbackRatio = 0.01,
    [double]$PriorMaxAllNoiseRatio = 0.20,
    [int]$NumKnownClasses = 12,
    [string]$ComplexMixRatio = "55,30,15",
    [double]$PriorDropoutP = 0.15,
    [double]$PriorCorruptionP = 0.10,
    [double]$ConsistencyWeight = 0.5,
    [int]$ArtifactEvery = 10,
    [int]$SoftNumWorkers = -1,
    [ValidateSet("auto", "off", "fp16", "bf16")]
    [string]$SoftAmpMode = "auto",
    [switch]$SoftSkipPostEval,
    [switch]$PhaseAMode,
    [string]$WarmStartCkpt = "",
    [string]$PhaseABaselineReport = "",
    [int]$PhaseAFreezeEpochs = 20,
    [double]$PhaseABackboneLr = 5e-5,
    [double]$PhaseAFusionLr = 4e-4,
    [double]$PhaseAGateMarginMain = 0.3,
    [double]$PhaseAGateMarginValid3 = 0.1
)

$ErrorActionPreference = "Stop"

$projectDir = Split-Path -Parent $PSScriptRoot
Set-Location $projectDir

if (Test-Path ".venv\Scripts\Activate.ps1") {
    . ".venv\Scripts\Activate.ps1"
}

$env:PYTHONUNBUFFERED = "1"
New-Item -ItemType Directory -Force -Path "logs", "saved_models", "saved_figs" | Out-Null

$runTs = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$runDir = Join-Path "logs" "two_stage_$runTs"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$masterLog = Join-Path $runDir "master.log"

function Write-Master {
    param([string]$Message)
    $Message | Tee-Object -FilePath $masterLog -Append
}

function Run-Stage {
    param(
        [string]$Name,
        [scriptblock]$Block
    )
    $stageLog = Join-Path $runDir "$Name.log"
    Write-Master "[$Name] start: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    & $Block 2>&1 | Tee-Object -FilePath $stageLog -Append
    if ($LASTEXITCODE -ne 0) {
        throw "[$Name] failed with exit code $LASTEXITCODE"
    }
    Write-Master "[$Name] done: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
}

Write-Master "[two_stage] start: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Master "[two_stage] cwd: $projectDir"
Write-Master "[two_stage] run_dir: $runDir"
Write-Master "[two_stage] cuda=$CudaId batch_size=$BatchSize max_epoch=$MaxEpoch"
Write-Master "[two_stage] soft_num_workers=$(if ($SoftNumWorkers -ge 0) { $SoftNumWorkers } else { 'auto' })"
Write-Master "[two_stage] soft_amp=$SoftAmpMode"
Write-Master "[two_stage] prior_gate: umap<=$PriorMaxUmapFallbackRatio hdb<=$PriorMaxHdbFallbackRatio all_noise<=$PriorMaxAllNoiseRatio"
Write-Master "[two_stage] soft_skip_post_eval=$SoftSkipPostEval"
Write-Master "[two_stage] targetmini_final_only=true"
Write-Master "[two_stage] num_known_classes=$NumKnownClasses"
Write-Master "[two_stage] complex_mix_ratio=$ComplexMixRatio prior_dropout=$PriorDropoutP prior_corruption=$PriorCorruptionP consistency_weight=$ConsistencyWeight"
Write-Master "[two_stage] artifact_every=$ArtifactEvery"
Write-Master "[two_stage] phase_a_mode=$PhaseAMode freeze_epochs=$PhaseAFreezeEpochs"

Run-Stage "audit_and_prior" {
    $env:OMP_NUM_THREADS = "1"
    $env:MKL_NUM_THREADS = "1"
    $env:OPENBLAS_NUM_THREADS = "1"
    $env:NUMEXPR_NUM_THREADS = "1"
    py -3 audit_baseline_structure.py `
        --cuda $CudaId `
        --batch_size $BatchSize `
        --num_layers $NumLayers `
        --ratio $Ratio `
        --ls $Ls `
        --ss $Ss `
        --dp $Dp `
        --hard $Hard `
        --dump_windows $WindowsDir `
        --with_priors `
        --prior_out_dir $PriorDir `
        --num_known_classes $NumKnownClasses `
        --prior_n_jobs $PriorNJobs `
        --prior_chunk_size $PriorChunkSize `
        --prior_backend $PriorBackend `
        --prior_max_umap_fallback_ratio $PriorMaxUmapFallbackRatio `
        --prior_max_hdb_fallback_ratio $PriorMaxHdbFallbackRatio `
        --prior_max_all_noise_ratio $PriorMaxAllNoiseRatio
}

Run-Stage "soft_fusion" {
    $softArgs = @(
        "train_soft_fusion.py",
        "--cuda", $CudaId,
        "--windows_dir", $WindowsDir,
        "--prior_dir", $PriorDir,
        "--batch_size", $BatchSize,
        "--num_layers", $NumLayers,
        "--ratio", $Ratio,
        "--ls", $Ls,
        "--ss", $Ss,
        "--dp", $Dp,
        "--hard", $Hard,
        "--max_epoch", $MaxEpoch,
        "--num_known_classes", $NumKnownClasses,
        "--complex_mix_ratio", $ComplexMixRatio,
        "--prior_dropout_p", $PriorDropoutP,
        "--prior_corruption_p", $PriorCorruptionP,
        "--consistency_weight", $ConsistencyWeight,
        "--artifact_every", $ArtifactEvery,
        "--amp", $SoftAmpMode,
        "--plot_mode", $PlotMode
    )
    if ($SoftNumWorkers -ge 0) {
        $softArgs += @("--num_workers", $SoftNumWorkers)
    }
    if ($SoftSkipPostEval) {
        $softArgs += @("--skip_post_eval")
    }
    if ($PhaseAMode) {
        if ([string]::IsNullOrWhiteSpace($WarmStartCkpt)) {
            throw "PhaseAMode requires -WarmStartCkpt"
        }
        if ([string]::IsNullOrWhiteSpace($PhaseABaselineReport)) {
            throw "PhaseAMode requires -PhaseABaselineReport"
        }
        $softArgs += @(
            "--phase_a_mode",
            "--warm_start_ckpt", $WarmStartCkpt,
            "--phase_a_baseline_report", $PhaseABaselineReport,
            "--phase_a_freeze_epochs", $PhaseAFreezeEpochs,
            "--phase_a_backbone_lr", $PhaseABackboneLr,
            "--phase_a_fusion_lr", $PhaseAFusionLr,
            "--phase_a_gate_margin_main", $PhaseAGateMarginMain,
            "--phase_a_gate_margin_valid3", $PhaseAGateMarginValid3
        )
    }
    py -3 @softArgs
}

Write-Master "[two_stage] done: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
