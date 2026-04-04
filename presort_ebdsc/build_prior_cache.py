import argparse
import datetime
import importlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from presort_ebdsc.prior_io import (
    load_window_split,
    save_prior_split,
    save_prior_vec_split,
    save_quality_split,
    write_meta,
)
from presort_ebdsc.umap_hdbscan_prior import UmapHdbscanPriorExtractor


CACHE_VERSION = "2.0.0"
EXPECTED_INPUT_DIM = 5
EXPECTED_PRIOR_DIM = 4
EXPECTED_PRIOR_VEC_DIM = 6
EXPECTED_QUALITY_DIM = 8
DEFAULT_MAX_UMAP_FALLBACK_RATIO = 0.01
DEFAULT_MAX_HDBSCAN_FALLBACK_RATIO = 0.01
DEFAULT_MAX_ALL_NOISE_RATIO = 0.20

PRIOR_VEC_FIELDS = [
    "p_conf",
    "p_anom",
    "n_clusters_norm",
    "largest_cluster_ratio",
    "prior_entropy",
    "prior_margin",
]

QUALITY_FIELDS = [
    "all_noise_flag",
    "fallback_umap_flag",
    "fallback_hdb_flag",
    "n_clusters_norm",
    "largest_cluster_ratio",
    "prior_entropy",
    "prior_margin",
    "boundary_ratio",
]

FEATURE_CONFIG = {
    "input_layout": ["TOA", "RF", "PW", "PA", "DOA"],
    "derived_features": [
        "PRI",
        "PW/PRI",
        "sin(DOA)",
        "cos(DOA)",
        "log1p(RF)",
        "log1p(PRI)",
    ],
    "normalization": "robust_scale(median/IQR)",
}


def ensure_prior_dependencies() -> None:
    required = {
        "umap": "umap-learn",
        "hdbscan": "hdbscan",
    }
    missing: List[str] = []
    for module_name, package_name in required.items():
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # pragma: no cover
            missing.append(f"{module_name} ({package_name}): {type(exc).__name__}: {exc}")

    if missing:
        raise RuntimeError(
            "prior dependency check failed. Missing/broken dependencies:\n"
            + "\n".join(f"  - {line}" for line in missing)
            + "\nInstall dependencies with: pip install umap-learn hdbscan"
        )


def _safe_ratio(num: int, den: int) -> float:
    den = max(1, int(den))
    return float(int(num)) / float(den)


def make_quality_thresholds(
    max_umap_fallback_ratio: float = DEFAULT_MAX_UMAP_FALLBACK_RATIO,
    max_hdbscan_fallback_ratio: float = DEFAULT_MAX_HDBSCAN_FALLBACK_RATIO,
    max_all_noise_ratio: float = DEFAULT_MAX_ALL_NOISE_RATIO,
) -> Dict[str, float]:
    return {
        "max_umap_fallback_ratio": float(max_umap_fallback_ratio),
        "max_hdbscan_fallback_ratio": float(max_hdbscan_fallback_ratio),
        "max_all_noise_ratio": float(max_all_noise_ratio),
    }


def evaluate_prior_quality_gate(
    split_stats: Dict[str, Dict[str, object]],
    thresholds: Dict[str, float],
) -> Dict[str, object]:
    split_summary: Dict[str, Dict[str, object]] = {}
    failures: List[str] = []

    for split, stats in split_stats.items():
        n_used = int(stats.get("n_used", 0))
        umap_rate = float(stats.get("umap_fallback_rate", _safe_ratio(int(stats.get("fallback_umap", 0)), n_used)))
        hdb_rate = float(
            stats.get("hdbscan_fallback_rate", _safe_ratio(int(stats.get("fallback_hdbscan", 0)), n_used))
        )
        all_noise_rate = float(
            stats.get("all_noise_rate", _safe_ratio(int(stats.get("all_noise_windows", 0)), n_used))
        )

        violations: List[str] = []
        if umap_rate > thresholds["max_umap_fallback_ratio"]:
            violations.append(
                f"umap_fallback_rate={umap_rate:.6f} > {thresholds['max_umap_fallback_ratio']:.6f}"
            )
        if hdb_rate > thresholds["max_hdbscan_fallback_ratio"]:
            violations.append(
                f"hdbscan_fallback_rate={hdb_rate:.6f} > {thresholds['max_hdbscan_fallback_ratio']:.6f}"
            )
        if all_noise_rate > thresholds["max_all_noise_ratio"]:
            violations.append(
                f"all_noise_rate={all_noise_rate:.6f} > {thresholds['max_all_noise_ratio']:.6f}"
            )

        passed = len(violations) == 0
        split_summary[split] = {
            "passed": passed,
            "n_used": n_used,
            "umap_fallback_rate": umap_rate,
            "hdbscan_fallback_rate": hdb_rate,
            "all_noise_rate": all_noise_rate,
            "violations": violations,
        }
        for v in violations:
            failures.append(f"[{split}] {v}")

    return {
        "passed": len(failures) == 0,
        "thresholds": {k: float(v) for k, v in thresholds.items()},
        "splits": split_summary,
        "failures": failures,
    }


def quality_gate_error_message(gate: Dict[str, object]) -> str:
    failures = gate.get("failures", [])
    if not failures:
        return "prior quality gate failed with unknown reason."
    lines = "\n".join(f"  - {line}" for line in failures)
    return f"prior quality gate failed:\n{lines}"


def _shape_str(arr: np.ndarray) -> str:
    return "x".join(str(v) for v in arr.shape)


def _validate_windows(inputs: np.ndarray, split: str) -> np.ndarray:
    x = np.asarray(inputs, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(
            f"[{split}] windows must be rank-3 [N,L,{EXPECTED_INPUT_DIM}], got shape={tuple(x.shape)}"
        )
    if x.shape[0] <= 0:
        raise ValueError(f"[{split}] windows are empty: shape={tuple(x.shape)}")
    if x.shape[2] != EXPECTED_INPUT_DIM:
        raise ValueError(
            f"[{split}] windows feature dim mismatch: expected {EXPECTED_INPUT_DIM}, got shape={tuple(x.shape)}"
        )
    return x


def extractor_config_from_args(args) -> Dict[str, object]:
    return {
        "umap_n_neighbors": args.umap_n_neighbors,
        "umap_min_dist": args.umap_min_dist,
        "umap_n_components": args.umap_n_components,
        "hdbscan_min_cluster_size": args.hdbscan_min_cluster_size,
        "hdbscan_min_samples": args.hdbscan_min_samples,
        "conf_cluster_ref_size": args.conf_cluster_ref_size,
        "density_k": args.density_k,
        "random_state": args.random_state,
        "num_known_classes": args.num_known_classes,
    }


def _build_chunk(
    inputs_chunk: np.ndarray,
    extractor_cfg: Dict[str, object],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    if inputs_chunk.shape[0] == 0:
        empty = np.empty((0, inputs_chunk.shape[1], EXPECTED_PRIOR_DIM), dtype=np.float32)
        empty_vec = np.empty((0, EXPECTED_PRIOR_VEC_DIM), dtype=np.float32)
        empty_q = np.empty((0, EXPECTED_QUALITY_DIM), dtype=np.float32)
        stats = {
            "fallback_umap": 0,
            "fallback_hdbscan": 0,
            "fallback_density": 0,
            "all_noise_windows": 0,
            "n_clusters": [],
        }
        return empty, empty_vec, empty_q, stats

    extractor = UmapHdbscanPriorExtractor(**extractor_cfg)
    priors_list: List[np.ndarray] = []
    prior_vec_list: List[np.ndarray] = []
    quality_list: List[np.ndarray] = []

    fallback_umap = 0
    fallback_hdb = 0
    fallback_density = 0
    all_noise = 0
    n_clusters: List[int] = []

    for i in range(inputs_chunk.shape[0]):
        p, prior_vec, q, report = extractor.extract(inputs_chunk[i])
        priors_list.append(p.astype(np.float32))
        prior_vec_list.append(prior_vec.astype(np.float32))
        quality_list.append(q.astype(np.float32))
        fallback_umap += int(report.umap_fallback)
        fallback_hdb += int(report.hdbscan_fallback)
        fallback_density += int(report.density_fallback)
        all_noise += int(report.all_noise_window)
        n_clusters.append(int(report.n_clusters))

    priors = np.stack(priors_list, axis=0).astype(np.float32)
    prior_vec = np.stack(prior_vec_list, axis=0).astype(np.float32)
    quality = np.stack(quality_list, axis=0).astype(np.float32)
    stats = {
        "fallback_umap": fallback_umap,
        "fallback_hdbscan": fallback_hdb,
        "fallback_density": fallback_density,
        "all_noise_windows": all_noise,
        "n_clusters": n_clusters,
    }
    return priors, prior_vec, quality, stats


def build_priors_for_split(
    inputs: np.ndarray,
    split: str,
    extractor_cfg: Dict[str, object],
    max_windows: int = 0,
    n_jobs: int = 1,
    chunk_size: int = 50,
    parallel_backend: str = "threading",
) -> Dict[str, object]:
    x = _validate_windows(inputs, split=split)

    n_total = int(x.shape[0])
    n_use = n_total if max_windows <= 0 else min(n_total, int(max_windows))
    if n_use <= 0:
        raise ValueError(
            f"[{split}] no windows selected: n_total={n_total}, max_windows={max_windows}"
        )

    if n_jobs <= 1:
        extractor = UmapHdbscanPriorExtractor(**extractor_cfg)
        priors_list: List[np.ndarray] = []
        prior_vec_list: List[np.ndarray] = []
        quality_list: List[np.ndarray] = []
        fallback_umap = 0
        fallback_hdb = 0
        fallback_density = 0
        all_noise = 0
        n_clusters = []

        iterator = range(n_use)
        for i in tqdm(iterator, desc=f"build_priors[{split}]", ncols=100):
            p, prior_vec, q, report = extractor.extract(x[i])
            priors_list.append(p.astype(np.float32))
            prior_vec_list.append(prior_vec.astype(np.float32))
            quality_list.append(q.astype(np.float32))
            fallback_umap += int(report.umap_fallback)
            fallback_hdb += int(report.hdbscan_fallback)
            fallback_density += int(report.density_fallback)
            all_noise += int(report.all_noise_window)
            n_clusters.append(int(report.n_clusters))

        if not priors_list:
            raise ValueError(f"[{split}] empty prior list after sequential build.")
        priors = np.stack(priors_list, axis=0).astype(np.float32)
        prior_vec = np.stack(prior_vec_list, axis=0).astype(np.float32)
        quality = np.stack(quality_list, axis=0).astype(np.float32)
    else:
        chunk_size = max(1, int(chunk_size))
        chunks = []
        for start in range(0, n_use, chunk_size):
            end = min(n_use, start + chunk_size)
            if end > start:
                chunks.append((start, end))

        if not chunks:
            raise ValueError(
                f"[{split}] no chunks generated: n_use={n_use}, chunk_size={chunk_size}"
            )

        chunk_arrays = [x[s:e] for s, e in chunks]
        results = Parallel(n_jobs=n_jobs, backend=parallel_backend)(
            delayed(_build_chunk)(chunk_inp, extractor_cfg)
            for chunk_inp in tqdm(chunk_arrays, desc=f"schedule_chunks[{split}]", ncols=100)
        )

        priors_chunks: List[np.ndarray] = []
        prior_vec_chunks: List[np.ndarray] = []
        quality_chunks: List[np.ndarray] = []
        fallback_umap = 0
        fallback_hdb = 0
        fallback_density = 0
        all_noise = 0
        n_clusters = []

        for p_chunk, v_chunk, q_chunk, stat in results:
            if p_chunk.shape[0] > 0:
                priors_chunks.append(p_chunk)
                prior_vec_chunks.append(v_chunk)
                quality_chunks.append(q_chunk)
            fallback_umap += int(stat["fallback_umap"])
            fallback_hdb += int(stat["fallback_hdbscan"])
            fallback_density += int(stat["fallback_density"])
            all_noise += int(stat["all_noise_windows"])
            n_clusters.extend(stat["n_clusters"])

        if not priors_chunks:
            raise ValueError(f"[{split}] empty prior chunks after parallel build.")
        priors = np.concatenate(priors_chunks, axis=0).astype(np.float32)
        prior_vec = np.concatenate(prior_vec_chunks, axis=0).astype(np.float32)
        quality = np.concatenate(quality_chunks, axis=0).astype(np.float32)

    priors = np.nan_to_num(priors, nan=0.0, posinf=1.0, neginf=0.0)
    priors = np.clip(priors, 0.0, 1.0)
    prior_vec = np.nan_to_num(prior_vec, nan=0.0, posinf=1.0, neginf=0.0)
    prior_vec = np.clip(prior_vec, 0.0, 1.0)
    quality = np.nan_to_num(quality, nan=0.0, posinf=1.0, neginf=0.0)
    quality = np.clip(quality, 0.0, 1.0)

    if priors.ndim != 3:
        raise ValueError(f"[{split}] priors must be rank-3 [N,L,P], got shape={tuple(priors.shape)}")
    if priors.shape[0] != n_use:
        raise ValueError(f"[{split}] N mismatch: windows={n_use}, priors={priors.shape[0]}")
    if priors.shape[1] != x.shape[1]:
        raise ValueError(f"[{split}] L mismatch: windows={x.shape[1]}, priors={priors.shape[1]}")
    if priors.shape[2] != EXPECTED_PRIOR_DIM:
        raise ValueError(
            f"[{split}] prior dim mismatch: expected {EXPECTED_PRIOR_DIM}, got {priors.shape[2]}"
        )
    if prior_vec.ndim != 2 or prior_vec.shape[0] != n_use or prior_vec.shape[1] != EXPECTED_PRIOR_VEC_DIM:
        raise ValueError(
            f"[{split}] prior vec shape mismatch: expected [N,{EXPECTED_PRIOR_VEC_DIM}], got {tuple(prior_vec.shape)}"
        )
    if quality.ndim != 2 or quality.shape[0] != n_use or quality.shape[1] != EXPECTED_QUALITY_DIM:
        raise ValueError(
            f"[{split}] quality shape mismatch: expected [N,{EXPECTED_QUALITY_DIM}], got {tuple(quality.shape)}"
        )

    return {
        "priors": priors,
        "prior_vec": prior_vec,
        "quality": quality,
        "n_total": n_total,
        "n_used": n_use,
        "fallback_umap": fallback_umap,
        "fallback_hdbscan": fallback_hdb,
        "fallback_density": fallback_density,
        "all_noise_windows": all_noise,
        "umap_fallback_rate": _safe_ratio(fallback_umap, n_use),
        "hdbscan_fallback_rate": _safe_ratio(fallback_hdb, n_use),
        "all_noise_rate": _safe_ratio(all_noise, n_use),
        "clusters_mean": float(np.mean(n_clusters)) if n_clusters else 0.0,
        "clusters_max": int(np.max(n_clusters)) if n_clusters else 0,
        "clusters_min": int(np.min(n_clusters)) if n_clusters else 0,
        "window_shape": list(x[:n_use].shape),
        "prior_shape": list(priors.shape),
        "prior_vec_shape": list(prior_vec.shape),
        "quality_shape": list(quality.shape),
    }


def build_and_save_priors_for_split(
    inputs: np.ndarray,
    out_dir: Path,
    split: str,
    extractor_cfg: Dict[str, object],
    max_windows: int = 0,
    n_jobs: int = 1,
    chunk_size: int = 50,
    parallel_backend: str = "threading",
) -> Dict[str, object]:
    result = build_priors_for_split(
        inputs=inputs,
        split=split,
        extractor_cfg=extractor_cfg,
        max_windows=max_windows,
        n_jobs=n_jobs,
        chunk_size=chunk_size,
        parallel_backend=parallel_backend,
    )
    priors = result.pop("priors")
    prior_vec = result.pop("prior_vec")
    quality = result.pop("quality")
    save_prior_split(out_dir, split, priors)
    save_prior_vec_split(out_dir, split, prior_vec)
    save_quality_split(out_dir, split, quality)
    result["prior_path"] = str((out_dir / f"{split}_priors.npy").resolve())
    result["prior_vec_path"] = str((out_dir / f"{split}_prior_vec.npy").resolve())
    result["quality_path"] = str((out_dir / f"{split}_q.npy").resolve())
    return result


def _meta_payload(
    windows_dir: Path,
    out_dir: Path,
    extractor_cfg: Dict[str, object],
    n_jobs: int,
    chunk_size: int,
    parallel_backend: str,
    window_source: str,
    num_known_classes: int,
) -> Dict[str, object]:
    return {
        "cache_version": CACHE_VERSION,
        "created_at": datetime.datetime.now().isoformat(),
        "windows_dir": str(windows_dir.resolve()),
        "out_dir": str(out_dir.resolve()),
        "window_source": window_source,
        "seed": extractor_cfg["random_state"],
        "feature_config": FEATURE_CONFIG,
        "umap_config": {
            "n_neighbors": extractor_cfg["umap_n_neighbors"],
            "min_dist": extractor_cfg["umap_min_dist"],
            "n_components": extractor_cfg["umap_n_components"],
            "random_state": extractor_cfg["random_state"],
        },
        "hdbscan_config": {
            "min_cluster_size": extractor_cfg["hdbscan_min_cluster_size"],
            "min_samples": extractor_cfg["hdbscan_min_samples"],
            "conf_cluster_ref_size": extractor_cfg["conf_cluster_ref_size"],
            "density_k": extractor_cfg["density_k"],
        },
        "extractor_config": {
            **extractor_cfg,
            "n_jobs": n_jobs,
            "chunk_size": chunk_size,
            "parallel_backend": parallel_backend,
        },
        "num_known_classes": int(num_known_classes),
        "prior_dim": EXPECTED_PRIOR_DIM,
        "prior_vec_dim": EXPECTED_PRIOR_VEC_DIM,
        "quality_dim": EXPECTED_QUALITY_DIM,
        "prior_vec_fields": PRIOR_VEC_FIELDS,
        "quality_fields": QUALITY_FIELDS,
        "splits": {},
    }


def main():
    parser = argparse.ArgumentParser(description="Build soft prior cache from fixed baseline windows.")
    parser.add_argument("--windows_dir", type=str, required=True, help="Directory containing train/valid *_inputs.npy")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for prior cache.")
    parser.add_argument("--splits", nargs="+", default=["train", "valid"], help="Splits to process.")
    parser.add_argument("--max_windows", type=int, default=0, help="Optional cap per split. <=0 means all.")

    parser.add_argument("--umap_n_neighbors", type=int, default=30)
    parser.add_argument("--umap_min_dist", type=float, default=0.1)
    parser.add_argument("--umap_n_components", type=int, default=2)
    parser.add_argument("--hdbscan_min_cluster_size", type=int, default=30)
    parser.add_argument("--hdbscan_min_samples", type=int, default=10)
    parser.add_argument("--conf_cluster_ref_size", type=int, default=64)
    parser.add_argument("--density_k", type=int, default=10)
    parser.add_argument("--random_state", type=int, default=3407)
    parser.add_argument(
        "--num_known_classes",
        type=int,
        default=12,
        help="Normalization denominator for n_clusters_norm in prior_vec/q.",
    )
    parser.add_argument("--n_jobs", type=int, default=1, help="Parallel jobs for per-window prior extraction.")
    parser.add_argument("--chunk_size", type=int, default=50, help="Windows per parallel chunk.")
    parser.add_argument(
        "--max_umap_fallback_ratio",
        type=float,
        default=DEFAULT_MAX_UMAP_FALLBACK_RATIO,
        help="Quality gate threshold for fallback UMAP ratio per split.",
    )
    parser.add_argument(
        "--max_hdbscan_fallback_ratio",
        type=float,
        default=DEFAULT_MAX_HDBSCAN_FALLBACK_RATIO,
        help="Quality gate threshold for fallback HDBSCAN ratio per split.",
    )
    parser.add_argument(
        "--max_all_noise_ratio",
        type=float,
        default=DEFAULT_MAX_ALL_NOISE_RATIO,
        help="Quality gate threshold for all-noise window ratio per split.",
    )
    parser.add_argument(
        "--parallel_backend",
        type=str,
        default="threading",
        choices=["threading", "loky"],
        help="joblib backend; threading is recommended on Windows.",
    )
    args = parser.parse_args()

    windows_dir = Path(args.windows_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_prior_dependencies()

    extractor_cfg = extractor_config_from_args(args)
    quality_thresholds = make_quality_thresholds(
        max_umap_fallback_ratio=args.max_umap_fallback_ratio,
        max_hdbscan_fallback_ratio=args.max_hdbscan_fallback_ratio,
        max_all_noise_ratio=args.max_all_noise_ratio,
    )
    summary = _meta_payload(
        windows_dir=windows_dir,
        out_dir=out_dir,
        extractor_cfg=extractor_cfg,
        n_jobs=args.n_jobs,
        chunk_size=args.chunk_size,
        parallel_backend=args.parallel_backend,
        window_source=f"fixed_windows:{windows_dir.resolve()}",
        num_known_classes=args.num_known_classes,
    )

    for split in args.splits:
        inputs, _targets = load_window_split(windows_dir, split)
        result = build_and_save_priors_for_split(
            inputs=inputs,
            out_dir=out_dir,
            split=split,
            extractor_cfg=extractor_cfg,
            max_windows=args.max_windows,
            n_jobs=args.n_jobs,
            chunk_size=args.chunk_size,
            parallel_backend=args.parallel_backend,
        )
        summary["splits"][split] = {"split": split, **result}
        print(
            f"[{split}] priors saved: {result['prior_shape']}, "
            f"all_noise={result['all_noise_windows']}, "
            f"fb_umap={result['fallback_umap']}, fb_hdb={result['fallback_hdbscan']}"
        )

    gate = evaluate_prior_quality_gate(summary["splits"], quality_thresholds)
    summary["quality_thresholds"] = quality_thresholds
    summary["quality_gate"] = gate

    meta_json = write_meta(out_dir, summary, filename="meta.json")
    legacy_meta = write_meta(out_dir, summary, filename="prior_cache_meta.json")
    print(f"prior cache metadata saved: {meta_json}")
    print(f"legacy metadata saved: {legacy_meta}")
    if not gate["passed"]:
        raise RuntimeError(quality_gate_error_message(gate))


if __name__ == "__main__":
    main()
