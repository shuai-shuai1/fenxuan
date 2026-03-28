import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from presort_ebdsc.prior_io import (
    load_window_split,
    save_prior_split,
    merge_json,
)
from presort_ebdsc.umap_hdbscan_prior import UmapHdbscanPriorExtractor


def _extractor_config_dict(args) -> Dict[str, object]:
    return {
        "umap_n_neighbors": args.umap_n_neighbors,
        "umap_min_dist": args.umap_min_dist,
        "umap_n_components": args.umap_n_components,
        "hdbscan_min_cluster_size": args.hdbscan_min_cluster_size,
        "hdbscan_min_samples": args.hdbscan_min_samples,
        "conf_cluster_ref_size": args.conf_cluster_ref_size,
        "density_k": args.density_k,
        "random_state": args.random_state,
    }


def _build_chunk(
    inputs_chunk: np.ndarray,
    extractor_cfg: Dict[str, object],
) -> Tuple[np.ndarray, Dict[str, object]]:
    extractor = UmapHdbscanPriorExtractor(**extractor_cfg)
    priors_list: List[np.ndarray] = []

    fallback_umap = 0
    fallback_hdb = 0
    fallback_density = 0
    all_noise = 0
    n_clusters: List[int] = []

    for i in range(inputs_chunk.shape[0]):
        p, report = extractor.extract(inputs_chunk[i])
        priors_list.append(p.astype(np.float32))
        fallback_umap += int(report.umap_fallback)
        fallback_hdb += int(report.hdbscan_fallback)
        fallback_density += int(report.density_fallback)
        all_noise += int(report.all_noise_window)
        n_clusters.append(int(report.n_clusters))

    priors = np.stack(priors_list, axis=0).astype(np.float32)
    stats = {
        "fallback_umap": fallback_umap,
        "fallback_hdbscan": fallback_hdb,
        "fallback_density": fallback_density,
        "all_noise_windows": all_noise,
        "n_clusters": n_clusters,
    }
    return priors, stats


def _build_split_priors(
    inputs: np.ndarray,
    extractor: UmapHdbscanPriorExtractor,
    extractor_cfg: Dict[str, object],
    split: str,
    max_windows: int = 0,
    n_jobs: int = 1,
    chunk_size: int = 50,
    parallel_backend: str = "threading",
) -> Dict[str, object]:
    n_total = int(inputs.shape[0])
    n_use = n_total if max_windows <= 0 else min(n_total, int(max_windows))

    if n_jobs <= 1:
        priors_list: List[np.ndarray] = []
        fallback_umap = 0
        fallback_hdb = 0
        fallback_density = 0
        all_noise = 0
        n_clusters = []

        iterator = range(n_use)
        for i in tqdm(iterator, desc=f"build_priors[{split}]", ncols=100):
            p, report = extractor.extract(inputs[i])
            priors_list.append(p.astype(np.float32))
            fallback_umap += int(report.umap_fallback)
            fallback_hdb += int(report.hdbscan_fallback)
            fallback_density += int(report.density_fallback)
            all_noise += int(report.all_noise_window)
            n_clusters.append(int(report.n_clusters))

        priors = np.stack(priors_list, axis=0).astype(np.float32)
    else:
        chunk_size = max(1, int(chunk_size))
        chunks = []
        for start in range(0, n_use, chunk_size):
            end = min(n_use, start + chunk_size)
            chunks.append((start, end))
        chunk_arrays = [inputs[s:e] for s, e in chunks]
        results = Parallel(n_jobs=n_jobs, backend=parallel_backend)(
            delayed(_build_chunk)(chunk_inp, extractor_cfg) for chunk_inp in tqdm(
                chunk_arrays, desc=f"schedule_chunks[{split}]", ncols=100
            )
        )

        priors_chunks: List[np.ndarray] = []
        fallback_umap = 0
        fallback_hdb = 0
        fallback_density = 0
        all_noise = 0
        n_clusters = []
        for p_chunk, stat in results:
            priors_chunks.append(p_chunk)
            fallback_umap += int(stat["fallback_umap"])
            fallback_hdb += int(stat["fallback_hdbscan"])
            fallback_density += int(stat["fallback_density"])
            all_noise += int(stat["all_noise_windows"])
            n_clusters.extend(stat["n_clusters"])
        priors = np.concatenate(priors_chunks, axis=0).astype(np.float32)

    priors = np.nan_to_num(priors, nan=0.0, posinf=1.0, neginf=0.0)
    priors = np.clip(priors, 0.0, 1.0)

    return {
        "priors": priors,
        "n_total": n_total,
        "n_used": n_use,
        "fallback_umap": fallback_umap,
        "fallback_hdbscan": fallback_hdb,
        "fallback_density": fallback_density,
        "all_noise_windows": all_noise,
        "clusters_mean": float(np.mean(n_clusters)) if n_clusters else 0.0,
        "clusters_max": int(np.max(n_clusters)) if n_clusters else 0,
        "clusters_min": int(np.min(n_clusters)) if n_clusters else 0,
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
    parser.add_argument("--n_jobs", type=int, default=1, help="Parallel jobs for per-window prior extraction.")
    parser.add_argument("--chunk_size", type=int, default=50, help="Windows per parallel chunk.")
    parser.add_argument(
        "--parallel_backend",
        type=str,
        default="threading",
        choices=["threading", "loky"],
        help="joblib backend; threading is recommended on Windows.",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    extractor_cfg = _extractor_config_dict(args)

    extractor = UmapHdbscanPriorExtractor(
        **extractor_cfg
    )

    summary: Dict[str, object] = {
        "windows_dir": os.path.abspath(args.windows_dir),
        "out_dir": os.path.abspath(args.out_dir),
        "prior_dim": 4,
        "splits": {},
        "extractor_config": {
            **extractor_cfg,
            "n_jobs": args.n_jobs,
            "chunk_size": args.chunk_size,
            "parallel_backend": args.parallel_backend,
        },
    }

    for split in args.splits:
        inputs, _targets = load_window_split(args.windows_dir, split)
        result = _build_split_priors(
            inputs=inputs,
            extractor=extractor,
            extractor_cfg=extractor_cfg,
            split=split,
            max_windows=args.max_windows,
            n_jobs=args.n_jobs,
            chunk_size=args.chunk_size,
            parallel_backend=args.parallel_backend,
        )
        priors = result.pop("priors")
        save_prior_split(args.out_dir, split, priors)
        summary["splits"][split] = result
        print(
            f"[{split}] priors saved: {priors.shape}, "
            f"all_noise={result['all_noise_windows']}, "
            f"fb_umap={result['fallback_umap']}, fb_hdb={result['fallback_hdbscan']}"
        )

    merge_json(os.path.join(args.out_dir, "prior_cache_meta.json"), summary)
    print(f"prior cache metadata saved: {os.path.join(args.out_dir, 'prior_cache_meta.json')}")


if __name__ == "__main__":
    main()
