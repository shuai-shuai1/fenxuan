from dataclasses import dataclass
from pathlib import Path


NUM_CLASSES = 12
WINDOW_SIZE = 1024

TRAIN_SIZE1 = 100
TRAIN_SIZE2 = 100
VALID_SIZE1 = 20
VALID_SIZE2 = 50
TESTING_MINI_SIZE1 = 20
TESTING_MINI_SIZE2 = 50
TARGETMINI_SIZE1 = 10
TARGETMINI_SIZE2 = 100

# Stage1 robust feature defaults.
PRI_EPS = 1e-6
PRI_FALLBACK = 1.0
RATIO_RAW_EXTREME = 1e4
RATIO_LOG_HARD_CLIP = 8.0
ROBUST_CLIP_LOW_Q = 0.005
ROBUST_CLIP_HIGH_Q = 0.995

# Stage1 prior-fit pool: allow using valid split for stronger prior.
PRIOR_FIT_USE_VALID = 1

# Stage1 robust statistics fit pool: using valid can reduce train-test domain shift.
ROBUST_STATS_USE_VALID = 1

# Train-only stratified resampling defaults.
TRAIN_CANDIDATE_FACTOR = 2.0
TRAIN_CLASS_FLOOR_RATIO = 0.20
COMPLEXITY_BINS = 3
DOMAIN_BINS_RF = 3
DOMAIN_BINS_DOA = 3
DOMAIN_BINS_PRI = 2
COMPLEXITY_KNN_K = 8

# Audit defaults.
AUDIT_SAMPLE_STRIDE = 8
NEAR_DUP_QUANTILE = 0.01

# Stage1 targeted enhancement for pri_bin=1 (minimal directional path).
PRI_BIN1_SPECIALIZED_ENABLE = 1
PRI_BIN1_MIN_TRAIN_WINDOWS = 400
PRI_BIN1_UMAP_N_NEIGHBORS = 15
PRI_BIN1_UMAP_MIN_DIST = 0.01
PRI_BIN1_MIN_CLUSTER_SIZE_FLOOR = 12
PRI_BIN1_MIN_CLUSTER_SIZE_SCALE = 0.6
PRI_BIN1_BLEND_MAX_ALPHA = 0.35
PRI_BIN1_BLEND_MIN_QUALITY_DELTA = 0.005
PRI_BIN1_BLEND_QUALITY_DENOM = 0.08

# Stage1 weak-zone backfill: only for pri_bin=1 + high-complexity + weak prior.
WEAKZONE_BACKFILL_ENABLE = 1
WEAKZONE_PRI_BIN_TARGET = 1
WEAKZONE_COMPLEXITY_BIN_MIN = 2
WEAKZONE_BACKFILL_K = 25
WEAKZONE_BACKFILL_ALPHA_MAX = 0.65
WEAKZONE_BACKFILL_QUALITY_PIVOT = 0.22
WEAKZONE_BACKFILL_QUALITY_DENOM = 0.10
WEAKZONE_BACKFILL_TRIGGER_ENTROPY = 0.95
WEAKZONE_BACKFILL_TRIGGER_CONF = (1.0 / NUM_CLASSES) + 0.02
WEAKZONE_BACKFILL_TRUST_CONF = 0.30
WEAKZONE_BACKFILL_TRUST_MARGIN = 0.08

# Stage1 quality gate (protect Stage2 from meaningless runs).
STAGE1_QUALITY_GATE_ENABLE = 1
STAGE1_GATE_MAX_FALLBACK_MINI = 0.45
STAGE1_GATE_MAX_FALLBACK_TARGET = 0.45
STAGE1_GATE_MAX_UNIFORM_MINI = 0.45
STAGE1_GATE_MAX_UNIFORM_TARGET = 0.45
STAGE1_GATE_MIN_MARGIN_MINI = 0.10
STAGE1_GATE_MIN_MARGIN_TARGET = 0.10
STAGE1_GATE_MIN_CONF_MINI = 0.24
STAGE1_GATE_MIN_CONF_TARGET = 0.24
STAGE1_GATE_MAX_LCR = 0.93

# Stage2 attention switch default (aligned with run.sh default behavior).
USE_ATTENTION_DEFAULT = 0


@dataclass(frozen=True)
class Paths:
    project_root: Path
    twostage_root: Path
    baseline_root: Path
    windows_dir: Path
    priors_dir: Path
    logs_dir: Path
    saved_models_dir: Path
    saved_figs_dir: Path


def resolve_paths() -> Paths:
    twostage_root = Path(__file__).resolve().parent
    project_root = twostage_root.parent
    baseline_root = project_root / "baseline"
    windows_dir = twostage_root / "artifacts" / "windows"
    priors_dir = twostage_root / "artifacts" / "priors"
    logs_dir = twostage_root / "logs"
    saved_models_dir = twostage_root / "saved_models"
    saved_figs_dir = twostage_root / "saved_figs"

    for p in [windows_dir, priors_dir, logs_dir, saved_models_dir, saved_figs_dir]:
        p.mkdir(parents=True, exist_ok=True)

    return Paths(
        project_root=project_root,
        twostage_root=twostage_root,
        baseline_root=baseline_root,
        windows_dir=windows_dir,
        priors_dir=priors_dir,
        logs_dir=logs_dir,
        saved_models_dir=saved_models_dir,
        saved_figs_dir=saved_figs_dir,
    )
