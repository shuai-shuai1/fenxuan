import argparse
import datetime
import os
import re
from functools import partial
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from config import (
    AUDIT_SAMPLE_STRIDE,
    COMPLEXITY_BINS,
    COMPLEXITY_KNN_K,
    DOMAIN_BINS_DOA,
    DOMAIN_BINS_PRI,
    DOMAIN_BINS_RF,
    NEAR_DUP_QUANTILE,
    NUM_CLASSES,
    PRI_EPS,
    PRI_BIN1_MIN_CLUSTER_SIZE_FLOOR,
    PRI_BIN1_MIN_CLUSTER_SIZE_SCALE,
    PRI_BIN1_BLEND_MAX_ALPHA,
    PRI_BIN1_BLEND_MIN_QUALITY_DELTA,
    PRI_BIN1_BLEND_QUALITY_DENOM,
    PRI_BIN1_MIN_TRAIN_WINDOWS,
    PRI_BIN1_SPECIALIZED_ENABLE,
    PRI_BIN1_UMAP_MIN_DIST,
    PRI_BIN1_UMAP_N_NEIGHBORS,
    PRI_FALLBACK,
    PRIOR_FIT_USE_VALID,
    RATIO_LOG_HARD_CLIP,
    RATIO_RAW_EXTREME,
    ROBUST_CLIP_HIGH_Q,
    ROBUST_CLIP_LOW_Q,
    ROBUST_STATS_USE_VALID,
    STAGE1_GATE_MAX_FALLBACK_MINI,
    STAGE1_GATE_MAX_FALLBACK_TARGET,
    STAGE1_GATE_MAX_LCR,
    STAGE1_GATE_MAX_UNIFORM_MINI,
    STAGE1_GATE_MAX_UNIFORM_TARGET,
    STAGE1_GATE_MIN_CONF_MINI,
    STAGE1_GATE_MIN_CONF_TARGET,
    STAGE1_GATE_MIN_MARGIN_MINI,
    STAGE1_GATE_MIN_MARGIN_TARGET,
    STAGE1_QUALITY_GATE_ENABLE,
    TARGETMINI_SIZE1,
    TARGETMINI_SIZE2,
    TESTING_MINI_SIZE1,
    TESTING_MINI_SIZE2,
    TRAIN_CANDIDATE_FACTOR,
    TRAIN_CLASS_FLOOR_RATIO,
    TRAIN_SIZE1,
    TRAIN_SIZE2,
    VALID_SIZE1,
    VALID_SIZE2,
    WEAKZONE_BACKFILL_ALPHA_MAX,
    WEAKZONE_BACKFILL_ENABLE,
    WEAKZONE_BACKFILL_K,
    WEAKZONE_BACKFILL_QUALITY_DENOM,
    WEAKZONE_BACKFILL_QUALITY_PIVOT,
    WEAKZONE_BACKFILL_TRIGGER_CONF,
    WEAKZONE_BACKFILL_TRIGGER_ENTROPY,
    WEAKZONE_BACKFILL_TRUST_CONF,
    WEAKZONE_BACKFILL_TRUST_MARGIN,
    WEAKZONE_COMPLEXITY_BIN_MIN,
    WEAKZONE_PRI_BIN_TARGET,
    resolve_paths,
)
from utils import dump_json, ensure_in_path, normalized_entropy, seed_everything, summarize_numeric, top2_margin


def _majority_label(target_seq: np.ndarray) -> int:
    y = target_seq.reshape(-1).astype(np.int64)
    y = np.clip(y, 0, NUM_CLASSES - 1)
    return int(np.bincount(y, minlength=NUM_CLASSES).argmax())


def _label_entropy(target_seq: np.ndarray) -> float:
    y = target_seq.reshape(-1).astype(np.int64)
    y = np.clip(y, 0, NUM_CLASSES - 1)
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float64)
    prob = counts / max(1.0, counts.sum())
    return float(normalized_entropy(prob.reshape(1, -1))[0])


def _window_feature_block(x: np.ndarray) -> Dict[str, np.ndarray]:
    toa = x[:, 0].astype(np.float32)
    rf = x[:, 1].astype(np.float32)
    pw = x[:, 2].astype(np.float32)
    pa = x[:, 3].astype(np.float32)
    doa = x[:, 4].astype(np.float32)

    pri = np.diff(toa, prepend=toa[:1]).astype(np.float32)
    pri_le_zero = pri <= 0
    pri_safe = np.where(pri <= PRI_EPS, PRI_FALLBACK, pri).astype(np.float32)

    ratio_raw = pw / np.maximum(pri_safe, PRI_EPS)
    ratio_raw_extreme = np.abs(ratio_raw) > RATIO_RAW_EXTREME
    ratio_log = np.sign(ratio_raw) * np.log1p(np.abs(ratio_raw))
    ratio_log_clip = np.clip(ratio_log, -RATIO_LOG_HARD_CLIP, RATIO_LOG_HARD_CLIP)

    def pack(v: np.ndarray) -> np.ndarray:
        return np.array(
            [
                np.mean(v),
                np.std(v),
                np.quantile(v, 0.10),
                np.quantile(v, 0.50),
                np.quantile(v, 0.90),
            ],
            dtype=np.float32,
        )

    feat = np.concatenate(
        [
            pack(toa),
            pack(rf),
            pack(pw),
            pack(pa),
            pack(doa),
            pack(pri_safe),
            pack(ratio_log_clip),
        ],
        axis=0,
    ).astype(np.float32)
    return {
        "feature": feat,
        "rf_med": np.float32(np.quantile(rf, 0.50)),
        "doa_med": np.float32(np.quantile(doa, 0.50)),
        "pri_med": np.float32(np.quantile(pri_safe, 0.50)),
        "pri_le_zero_ratio": np.float32(np.mean(pri_le_zero)),
        "ratio_raw_extreme_ratio": np.float32(np.mean(ratio_raw_extreme)),
        "ratio_log_clip_ratio": np.float32(np.mean(np.abs(ratio_log) > RATIO_LOG_HARD_CLIP)),
        "rf_std": np.float32(np.std(rf)),
    }


def _extract_stage1_feature_row(
    input_row: np.ndarray,
    target_row: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.int64, np.float32, np.float32]:
    block = _window_feature_block(input_row)
    feat = np.asarray(block["feature"], dtype=np.float32)
    dom = np.array([block["rf_med"], block["doa_med"], block["pri_med"]], dtype=np.float32)
    dg = np.array(
        [
            block["pri_le_zero_ratio"],
            block["ratio_raw_extreme_ratio"],
            block["ratio_log_clip_ratio"],
        ],
        dtype=np.float32,
    )
    major = np.int64(_majority_label(target_row))
    ent = np.float32(_label_entropy(target_row))
    rstd = np.float32(block["rf_std"])
    return feat, dom, dg, major, ent, rstd


def _extract_stage1_features(
    inputs: np.ndarray,
    targets: np.ndarray,
    n_jobs: int = 1,
    parallel_backend: str = "threading",
    min_parallel_n: int = 512,
) -> Dict[str, np.ndarray]:
    n = int(inputs.shape[0])
    feats = np.zeros((n, 35), dtype=np.float32)
    domain = np.zeros((n, 3), dtype=np.float32)
    diag = np.zeros((n, 3), dtype=np.float32)
    majority = np.zeros((n,), dtype=np.int64)
    entropy = np.zeros((n,), dtype=np.float32)
    rf_std = np.zeros((n,), dtype=np.float32)

    backend = str(parallel_backend).strip().lower()
    n_jobs_eff = _sanitize_n_jobs(n_jobs)
    use_parallel = bool((backend != "serial") and (n_jobs_eff != 1) and (n >= int(max(1, min_parallel_n))))

    if use_parallel:
        try:
            from joblib import Parallel, delayed

            prefer = "threads" if backend == "threading" else None
            rows = Parallel(n_jobs=n_jobs_eff, prefer=prefer, batch_size="auto")(
                delayed(_extract_stage1_feature_row)(inputs[i], targets[i]) for i in range(n)
            )
            for i, (feat, dom, dg, major, ent, rstd) in enumerate(rows):
                feats[i] = feat
                domain[i] = dom
                diag[i] = dg
                majority[i] = major
                entropy[i] = ent
                rf_std[i] = rstd
        except Exception as exc:
            print(f"[Stage1Feat] parallel extract fallback to serial: {exc}")
            for i in range(n):
                feat, dom, dg, major, ent, rstd = _extract_stage1_feature_row(inputs[i], targets[i])
                feats[i] = feat
                domain[i] = dom
                diag[i] = dg
                majority[i] = major
                entropy[i] = ent
                rf_std[i] = rstd
    else:
        for i in range(n):
            feat, dom, dg, major, ent, rstd = _extract_stage1_feature_row(inputs[i], targets[i])
            feats[i] = feat
            domain[i] = dom
            diag[i] = dg
            majority[i] = major
            entropy[i] = ent
            rf_std[i] = rstd

    return {
        "feature": feats,
        "domain": domain,
        "diag": diag,
        "majority": majority,
        "label_entropy": entropy,
        "rf_std": rf_std,
    }


def _fit_robust_stats(x_train: np.ndarray) -> Dict[str, np.ndarray]:
    low = np.quantile(x_train, ROBUST_CLIP_LOW_Q, axis=0).astype(np.float32)
    high = np.quantile(x_train, ROBUST_CLIP_HIGH_Q, axis=0).astype(np.float32)
    med = np.median(x_train, axis=0).astype(np.float32)
    iqr = (np.quantile(x_train, 0.75, axis=0) - np.quantile(x_train, 0.25, axis=0)).astype(np.float32)
    iqr = np.where(iqr < 1e-6, 1.0, iqr)
    return {"low": low, "high": high, "med": med, "iqr": iqr}


def _apply_robust_stats(x: np.ndarray, stats: Dict[str, np.ndarray]) -> np.ndarray:
    clipped = np.clip(x, stats["low"], stats["high"])
    return ((clipped - stats["med"]) / stats["iqr"]).astype(np.float32)


def _quantile_bin(x: np.ndarray, bins: int) -> np.ndarray:
    if bins <= 1:
        return np.zeros((x.shape[0],), dtype=np.int64)
    qs = np.quantile(x, np.linspace(0.0, 1.0, bins + 1))
    qs = np.unique(qs)
    if qs.shape[0] <= 2:
        return np.zeros((x.shape[0],), dtype=np.int64)
    edges = qs[1:-1]
    return np.digitize(x, edges, right=False).astype(np.int64)


def _fit_bin_edges(x: np.ndarray, bins: int) -> np.ndarray:
    if bins <= 1:
        return np.array([], dtype=np.float32)
    qs = np.quantile(x, np.linspace(0.0, 1.0, bins + 1))
    qs = np.unique(qs)
    if qs.shape[0] <= 2:
        return np.array([], dtype=np.float32)
    return qs[1:-1].astype(np.float32)


def _assign_bin_from_edges(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    if edges is None or int(edges.shape[0]) == 0:
        return np.zeros((x.shape[0],), dtype=np.int64)
    return np.digitize(x, edges, right=False).astype(np.int64)


def _compute_complexity_score(x_feat: np.ndarray, label_entropy: np.ndarray, rf_std: np.ndarray) -> np.ndarray:
    n = int(x_feat.shape[0])
    if n <= 2:
        return np.zeros((n,), dtype=np.float32)

    k = int(min(max(2, COMPLEXITY_KNN_K), max(2, n - 1)))
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn.fit(x_feat)
    d, _ = nn.kneighbors(x_feat)
    local_sparse = d[:, 1:].mean(axis=1)

    d_norm = (local_sparse - local_sparse.min()) / max(1e-6, local_sparse.max() - local_sparse.min())
    rf_norm = (rf_std - rf_std.min()) / max(1e-6, rf_std.max() - rf_std.min())
    return (0.45 * label_entropy + 0.40 * d_norm + 0.15 * rf_norm).astype(np.float32)


def _prior_mode_stats(prior_vec: np.ndarray, decimals: int = 6, topk: int = 10) -> Dict:
    x = np.round(np.asarray(prior_vec, dtype=np.float32), decimals=decimals)
    n = int(x.shape[0])
    if n <= 0:
        return {
            "n_windows": 0,
            "unique_modes": 0,
            "unique_ratio": 0.0,
            "top1_share": 0.0,
            "top3_share": 0.0,
            "modes_to_cover": {"p50": 0, "p80": 0, "p90": 0, "p95": 0},
            "mode_share_distribution": {">=0.10": 0, ">=0.05": 0, ">=0.01": 0, "<0.01": 0},
            "top_modes": [],
        }

    x_view = np.ascontiguousarray(x).view(np.dtype((np.void, x.dtype.itemsize * x.shape[1])))
    _, first_idx, counts = np.unique(x_view, return_index=True, return_counts=True)
    order = np.argsort(-counts)
    counts_sorted = counts[order].astype(np.int64)
    shares = counts_sorted.astype(np.float64) / max(1, n)
    mode_vecs = x[first_idx[order]]
    cum = np.cumsum(shares)

    def modes_for_cover(cov: float) -> int:
        return int(np.searchsorted(cum, cov, side="left") + 1)

    top_modes = []
    for i in range(min(topk, counts_sorted.shape[0])):
        vec = mode_vecs[i]
        top_modes.append(
            {
                "rank": int(i + 1),
                "count": int(counts_sorted[i]),
                "share": float(shares[i]),
                "top_class": int(np.argmax(vec)),
                "max_prob": float(np.max(vec)),
                "entropy": float(normalized_entropy(vec.reshape(1, -1))[0]),
            }
        )

    return {
        "n_windows": int(n),
        "unique_modes": int(counts_sorted.shape[0]),
        "unique_ratio": float(counts_sorted.shape[0] / max(1, n)),
        "top1_share": float(shares[0]),
        "top3_share": float(np.sum(shares[:3])),
        "modes_to_cover": {
            "p50": modes_for_cover(0.50),
            "p80": modes_for_cover(0.80),
            "p90": modes_for_cover(0.90),
            "p95": modes_for_cover(0.95),
        },
        "mode_share_distribution": {
            ">=0.10": int(np.sum(shares >= 0.10)),
            ">=0.05": int(np.sum(shares >= 0.05)),
            ">=0.01": int(np.sum(shares >= 0.01)),
            "<0.01": int(np.sum(shares < 0.01)),
        },
        "top_modes": top_modes,
    }


def _complexity_bucket_stats(comp_bin: np.ndarray, prior_pack: Dict[str, np.ndarray]) -> Dict:
    out = {}
    if comp_bin.size == 0:
        return out
    max_bin = int(np.max(comp_bin))
    n = int(comp_bin.shape[0])
    for b in range(max_bin + 1):
        idx = comp_bin == b
        if not np.any(idx):
            continue
        out[str(b)] = {
            "count": int(np.sum(idx)),
            "ratio": float(np.sum(idx) / max(1, n)),
            "prior_entropy": summarize_numeric(prior_pack["prior_entropy"][idx]),
            "prior_margin": summarize_numeric(prior_pack["prior_margin"][idx]),
            "prior_confidence": summarize_numeric(prior_pack["prior_confidence"][idx]),
            "all_noise_ratio": float(np.mean(prior_pack["all_noise_flag"][idx])),
            "fallback_ratio": float(np.mean(prior_pack["fallback_flag"][idx])),
        }
    return out


def _complexity_pri_joint_stats(comp_bin: np.ndarray, pri_bin: np.ndarray, prior_pack: Dict[str, np.ndarray]) -> Dict:
    out = {}
    if comp_bin.size == 0 or pri_bin.size == 0:
        return out
    n = int(comp_bin.shape[0])
    max_c = int(np.max(comp_bin))
    max_p = int(np.max(pri_bin))

    for c in range(max_c + 1):
        row = {}
        c_mask = comp_bin == c
        c_count = int(np.sum(c_mask))
        for p in range(max_p + 1):
            mask = c_mask & (pri_bin == p)
            cnt = int(np.sum(mask))
            if cnt <= 0:
                continue
            cell = {
                "count": cnt,
                "ratio_in_split": float(cnt / max(1, n)),
                "ratio_in_complexity_bin": float(cnt / max(1, c_count)),
                "prior_entropy_mean": float(np.mean(prior_pack["prior_entropy"][mask])),
                "prior_margin_mean": float(np.mean(prior_pack["prior_margin"][mask])),
                "prior_confidence_mean": float(np.mean(prior_pack["prior_confidence"][mask])),
                "all_noise_ratio": float(np.mean(prior_pack["all_noise_flag"][mask])),
                "fallback_ratio": float(np.mean(prior_pack["fallback_flag"][mask])),
            }
            if cnt >= 10:
                cell["top1_mode_share"] = float(_prior_mode_stats(prior_pack["prior_vec"][mask], topk=1)["top1_share"])
            row[str(p)] = cell
        if row:
            out[str(c)] = row
    return out


def _prior_subset_summary(prior_pack: Dict[str, np.ndarray], mask: np.ndarray) -> Dict:
    cnt = int(np.sum(mask))
    n = int(mask.shape[0])
    if cnt <= 0:
        return {
            "count": 0,
            "ratio": 0.0,
            "prior_entropy": None,
            "prior_margin": None,
            "prior_confidence": None,
            "all_noise_ratio": None,
            "fallback_ratio": None,
            "top1_mode_share": None,
        }

    subset_vec = prior_pack["prior_vec"][mask]
    mode_stats = _prior_mode_stats(subset_vec, decimals=6, topk=1)
    return {
        "count": cnt,
        "ratio": float(cnt / max(1, n)),
        "prior_entropy": summarize_numeric(prior_pack["prior_entropy"][mask]),
        "prior_margin": summarize_numeric(prior_pack["prior_margin"][mask]),
        "prior_confidence": summarize_numeric(prior_pack["prior_confidence"][mask]),
        "all_noise_ratio": float(np.mean(prior_pack["all_noise_flag"][mask])),
        "fallback_ratio": float(np.mean(prior_pack["fallback_flag"][mask])),
        "top1_mode_share": float(mode_stats["top1_share"]),
    }


def _prior_quality_score(prior_pack: Dict[str, np.ndarray]) -> np.ndarray:
    # Higher is better: prioritize margin/confidence while still penalizing high entropy.
    return (
        0.60 * np.asarray(prior_pack["prior_margin"], dtype=np.float32)
        + 0.30 * np.asarray(prior_pack["prior_confidence"], dtype=np.float32)
        + 0.10 * (1.0 - np.asarray(prior_pack["prior_entropy"], dtype=np.float32))
    ).astype(np.float32)


def _blend_prior_pack(
    global_pack: Dict[str, np.ndarray],
    spec_pack: Dict[str, np.ndarray],
) -> tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    delta_margin = (spec_pack["prior_margin"] - global_pack["prior_margin"]).astype(np.float32)
    delta_conf = (spec_pack["prior_confidence"] - global_pack["prior_confidence"]).astype(np.float32)
    delta_entropy = (global_pack["prior_entropy"] - spec_pack["prior_entropy"]).astype(np.float32)
    # Joint improvement: only reward samples where all three target metrics move in desired direction.
    q_delta = np.minimum(np.minimum(delta_margin, delta_conf), delta_entropy).astype(np.float32)
    spec_ok = ((spec_pack["all_noise_flag"] < 0.5) & (spec_pack["fallback_flag"] < 0.5)).astype(np.float32)
    better_disc = ((delta_margin > 0.0) & (delta_conf > 0.0) & (delta_entropy > 0.0)).astype(np.float32)
    alpha = np.clip(
        (q_delta - float(PRI_BIN1_BLEND_MIN_QUALITY_DELTA)) / max(1e-6, float(PRI_BIN1_BLEND_QUALITY_DENOM)),
        0.0,
        1.0,
    ).astype(np.float32)
    alpha = (float(PRI_BIN1_BLEND_MAX_ALPHA) * alpha * spec_ok * better_disc).astype(np.float32)

    fused_vec = (
        (1.0 - alpha[:, None]) * np.asarray(global_pack["prior_vec"], dtype=np.float32)
        + alpha[:, None] * np.asarray(spec_pack["prior_vec"], dtype=np.float32)
    ).astype(np.float32)
    row_sum = np.sum(fused_vec, axis=1, keepdims=True)
    bad = row_sum.squeeze(-1) <= 1e-8
    fused_vec[bad] = 1.0 / NUM_CLASSES
    fused_vec = fused_vec / np.maximum(np.sum(fused_vec, axis=1, keepdims=True), 1e-8)

    fused_conf = np.max(fused_vec, axis=1).astype(np.float32)
    fused_ent = normalized_entropy(fused_vec).astype(np.float32)
    fused_margin = top2_margin(fused_vec).astype(np.float32)
    fused_all_noise = (((1.0 - alpha) * global_pack["all_noise_flag"] + alpha * spec_pack["all_noise_flag"]) > 0.5).astype(np.float32)
    fused_fallback = (
        (fused_all_noise > 0.5)
        | (fused_ent > 0.98)
        | (fused_conf < (1.0 / NUM_CLASSES + 0.02))
    ).astype(np.float32)
    fused_vec[fused_fallback > 0.5] = 1.0 / NUM_CLASSES
    fused_conf = np.max(fused_vec, axis=1).astype(np.float32)
    fused_ent = normalized_entropy(fused_vec).astype(np.float32)
    fused_margin = top2_margin(fused_vec).astype(np.float32)

    fused = {
        "prior_vec": fused_vec.astype(np.float32),
        "prior_confidence": fused_conf,
        "prior_entropy": fused_ent,
        "prior_margin": fused_margin,
        "all_noise_flag": fused_all_noise,
        "fallback_flag": fused_fallback,
    }
    blend_diag = {
        "alpha": alpha.astype(np.float32),
        "quality_delta": q_delta.astype(np.float32),
        "spec_ok": spec_ok.astype(np.float32),
        "better_disc": better_disc.astype(np.float32),
    }
    return fused, blend_diag


def _fit_backfill_knn(z_ref: np.ndarray, y_ref: np.ndarray, k: int) -> Dict:
    n = int(z_ref.shape[0])
    if n <= 1:
        return {"active": False}
    k_eff = int(min(max(2, int(k)), n))
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
    nn.fit(z_ref)
    return {
        "active": True,
        "nn": nn,
        "y_ref": y_ref.astype(np.int64),
        "k": k_eff,
        "ref_n": n,
    }


def _knn_prob_predict(model: Dict, z_query: np.ndarray) -> np.ndarray:
    dist, idx = model["nn"].kneighbors(z_query, return_distance=True)
    y_nei = model["y_ref"][idx]  # [N, K]
    w = 1.0 / np.maximum(dist, 1e-4)
    w = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-8)
    out = np.zeros((z_query.shape[0], NUM_CLASSES), dtype=np.float32)
    for c in range(NUM_CLASSES):
        out[:, c] = np.sum(w * (y_nei == c), axis=1)
    out = out / np.maximum(np.sum(out, axis=1, keepdims=True), 1e-8)
    return out.astype(np.float32)


def _refresh_prior_metrics(prior_pack: Dict[str, np.ndarray]) -> None:
    prior_vec = np.asarray(prior_pack["prior_vec"], dtype=np.float32)
    row_sum = np.sum(prior_vec, axis=1, keepdims=True)
    bad = row_sum.squeeze(-1) <= 1e-8
    if np.any(bad):
        prior_vec[bad] = 1.0 / NUM_CLASSES
        row_sum = np.sum(prior_vec, axis=1, keepdims=True)
    prior_vec = prior_vec / np.maximum(row_sum, 1e-8)
    prior_pack["prior_vec"] = prior_vec.astype(np.float32)
    prior_pack["prior_confidence"] = np.max(prior_vec, axis=1).astype(np.float32)
    prior_pack["prior_entropy"] = normalized_entropy(prior_vec).astype(np.float32)
    prior_pack["prior_margin"] = top2_margin(prior_vec).astype(np.float32)
    conf_thr = float((1.0 / NUM_CLASSES) + 0.02)
    prior_pack["fallback_flag"] = (
        (prior_pack["all_noise_flag"] > 0.5)
        | (prior_pack["prior_entropy"] > 0.98)
        | (prior_pack["prior_confidence"] < conf_thr)
    ).astype(np.float32)


def _apply_weakzone_backfill(
    split: str,
    prior_pack: Dict[str, np.ndarray],
    z_split: np.ndarray,
    split_bucket: Dict[str, np.ndarray],
    backfill_knn: Dict,
) -> Dict[str, float]:
    diag = {
        "active": False,
        "weak_count": 0,
        "triggered_count": 0,
        "triggered_ratio": 0.0,
        "trusted_count": 0,
        "trusted_ratio": 0.0,
        "alpha_mean": 0.0,
        "alpha_max": 0.0,
        "fallback_before": 0.0,
        "fallback_after": 0.0,
        "entropy_before": 0.0,
        "entropy_after": 0.0,
        "margin_before": 0.0,
        "margin_after": 0.0,
        "conf_before": 0.0,
        "conf_after": 0.0,
    }
    if not backfill_knn.get("active", False):
        return diag

    pri_bin = split_bucket["pri_bin"]
    comp_bin = split_bucket["complexity_bin"]
    weak_mask = (pri_bin == int(WEAKZONE_PRI_BIN_TARGET)) & (comp_bin >= int(WEAKZONE_COMPLEXITY_BIN_MIN))
    weak_count = int(np.sum(weak_mask))
    diag["weak_count"] = weak_count
    if weak_count <= 0:
        return diag

    q = _prior_quality_score(prior_pack)
    trigger_mask = weak_mask & (
        (prior_pack["fallback_flag"] > 0.5)
        | (prior_pack["prior_entropy"] > float(WEAKZONE_BACKFILL_TRIGGER_ENTROPY))
        | (prior_pack["prior_confidence"] < float(WEAKZONE_BACKFILL_TRIGGER_CONF))
    )
    triggered_count = int(np.sum(trigger_mask))
    diag["triggered_count"] = triggered_count
    diag["triggered_ratio"] = float(triggered_count / max(1, weak_count))
    if triggered_count <= 0:
        return diag

    idx = np.where(trigger_mask)[0]
    old_vec = prior_pack["prior_vec"][idx].copy()
    old_ent = prior_pack["prior_entropy"][idx].copy()
    old_margin = prior_pack["prior_margin"][idx].copy()
    old_conf = prior_pack["prior_confidence"][idx].copy()
    old_fb = prior_pack["fallback_flag"][idx].copy()

    knn_vec = _knn_prob_predict(backfill_knn, z_split[idx])
    alpha = np.clip(
        (float(WEAKZONE_BACKFILL_QUALITY_PIVOT) - q[idx]) / max(1e-6, float(WEAKZONE_BACKFILL_QUALITY_DENOM)),
        0.0,
        1.0,
    ).astype(np.float32)
    alpha = (float(WEAKZONE_BACKFILL_ALPHA_MAX) * alpha).astype(np.float32)

    new_vec = ((1.0 - alpha[:, None]) * old_vec + alpha[:, None] * knn_vec).astype(np.float32)
    prior_pack["prior_vec"][idx] = new_vec
    _refresh_prior_metrics(prior_pack)

    # Promote backfilled samples out of all_noise/fallback only when knn prior is sufficiently discriminative.
    knn_conf = np.max(knn_vec, axis=1).astype(np.float32)
    knn_margin = top2_margin(knn_vec).astype(np.float32)
    trusted_local = (
        (alpha > 1e-6)
        & (knn_conf >= float(WEAKZONE_BACKFILL_TRUST_CONF))
        & (knn_margin >= float(WEAKZONE_BACKFILL_TRUST_MARGIN))
    )
    if np.any(trusted_local):
        trusted_idx = idx[trusted_local]
        prior_pack["all_noise_flag"][trusted_idx] = 0.0
        _refresh_prior_metrics(prior_pack)

    new_ent = prior_pack["prior_entropy"][idx]
    new_margin = prior_pack["prior_margin"][idx]
    new_conf = prior_pack["prior_confidence"][idx]
    new_fb = prior_pack["fallback_flag"][idx]

    trusted_count = int(np.sum(trusted_local))
    diag.update(
        {
            "active": True,
            "trusted_count": trusted_count,
            "trusted_ratio": float(trusted_count / max(1, triggered_count)),
            "alpha_mean": float(np.mean(alpha)),
            "alpha_max": float(np.max(alpha)),
            "fallback_before": float(np.mean(old_fb)),
            "fallback_after": float(np.mean(new_fb)),
            "entropy_before": float(np.mean(old_ent)),
            "entropy_after": float(np.mean(new_ent)),
            "margin_before": float(np.mean(old_margin)),
            "margin_after": float(np.mean(new_margin)),
            "conf_before": float(np.mean(old_conf)),
            "conf_after": float(np.mean(new_conf)),
        }
    )
    return diag


def _build_stage1_quality_gate(audit: Dict) -> Dict:
    if not bool(int(STAGE1_QUALITY_GATE_ENABLE)):
        return {"enabled": False, "pass": True, "checks": {}, "failed_checks": [], "warnings": []}

    q = audit["stage1_prior_quality"]
    mode = audit["stage1_mode_collapse"]
    # Hard checks: directly related to mini/target prior usability.
    hard_checks = {
        "mini_fallback": float(q["testing_loader_mini"]["fallback_ratio"]) <= float(STAGE1_GATE_MAX_FALLBACK_MINI),
        "target_fallback": float(q["targetmini"]["fallback_ratio"]) <= float(STAGE1_GATE_MAX_FALLBACK_TARGET),
        "mini_uniform_top1": float(mode["testing_loader_mini"]["top1_share"]) <= float(STAGE1_GATE_MAX_UNIFORM_MINI),
        "target_uniform_top1": float(mode["targetmini"]["top1_share"]) <= float(STAGE1_GATE_MAX_UNIFORM_TARGET),
        "mini_margin": float(q["testing_loader_mini"]["prior_margin"]["mean"]) >= float(STAGE1_GATE_MIN_MARGIN_MINI),
        "target_margin": float(q["targetmini"]["prior_margin"]["mean"]) >= float(STAGE1_GATE_MIN_MARGIN_TARGET),
        "mini_conf": float(q["testing_loader_mini"]["prior_confidence"]["mean"]) >= float(STAGE1_GATE_MIN_CONF_MINI),
        "target_conf": float(q["targetmini"]["prior_confidence"]["mean"]) >= float(STAGE1_GATE_MIN_CONF_TARGET),
    }
    # LCR is kept as warning (not hard fail): prior is auxiliary, not primary path.
    warn_checks = {
        "largest_cluster_ratio": float(q["train"]["largest_cluster_ratio"]) <= float(STAGE1_GATE_MAX_LCR),
    }
    failed = [k for k, ok in hard_checks.items() if not ok]
    warnings = [k for k, ok in warn_checks.items() if not ok]
    return {
        "enabled": True,
        "pass": len(failed) == 0,
        "checks": {**hard_checks, **warn_checks},
        "failed_checks": failed,
        "warnings": warnings,
        "thresholds": {
            "max_fallback_mini": float(STAGE1_GATE_MAX_FALLBACK_MINI),
            "max_fallback_target": float(STAGE1_GATE_MAX_FALLBACK_TARGET),
            "max_uniform_top1_mini": float(STAGE1_GATE_MAX_UNIFORM_MINI),
            "max_uniform_top1_target": float(STAGE1_GATE_MAX_UNIFORM_TARGET),
            "min_margin_mini": float(STAGE1_GATE_MIN_MARGIN_MINI),
            "min_margin_target": float(STAGE1_GATE_MIN_MARGIN_TARGET),
            "min_conf_mini": float(STAGE1_GATE_MIN_CONF_MINI),
            "min_conf_target": float(STAGE1_GATE_MIN_CONF_TARGET),
            "max_largest_cluster_ratio": float(STAGE1_GATE_MAX_LCR),
        },
    }


def _build_train_sampling_tags(
    x_train: np.ndarray,
    majority: np.ndarray,
    label_entropy: np.ndarray,
    domain_raw: np.ndarray,
    rf_std: np.ndarray,
    seed: int,
) -> Dict[str, np.ndarray]:
    complexity = _compute_complexity_score(x_train, label_entropy, rf_std)
    comp_edges = _fit_bin_edges(complexity, COMPLEXITY_BINS)
    rf_edges = _fit_bin_edges(domain_raw[:, 0], DOMAIN_BINS_RF)
    doa_edges = _fit_bin_edges(domain_raw[:, 1], DOMAIN_BINS_DOA)
    pri_edges = _fit_bin_edges(domain_raw[:, 2], DOMAIN_BINS_PRI)

    comp_bin = _assign_bin_from_edges(complexity, comp_edges)
    rf_bin = _assign_bin_from_edges(domain_raw[:, 0], rf_edges)
    doa_bin = _assign_bin_from_edges(domain_raw[:, 1], doa_edges)
    pri_bin = _assign_bin_from_edges(domain_raw[:, 2], pri_edges)
    domain_bin = (rf_bin * 100 + doa_bin * 10 + pri_bin).astype(np.int64)

    cls_cnt = np.bincount(majority, minlength=NUM_CLASSES).astype(np.float64)
    class_w = 1.0 / np.sqrt(np.maximum(1.0, cls_cnt))
    floor = float(np.mean(class_w) * TRAIN_CLASS_FLOOR_RATIO)
    class_w = np.maximum(class_w, floor)

    comp_cnt = np.bincount(comp_bin, minlength=max(1, int(comp_bin.max()) + 1)).astype(np.float64)
    comp_w = 1.0 / np.sqrt(np.maximum(1.0, comp_cnt))

    dvals, dcnt = np.unique(domain_bin, return_counts=True)
    dmap = {int(v): float(c) for v, c in zip(dvals, dcnt)}
    domain_w = np.array([1.0 / np.sqrt(max(1.0, dmap[int(v)])) for v in domain_bin], dtype=np.float64)

    sample_w = class_w[majority] * comp_w[comp_bin] * domain_w
    sample_p = sample_w / np.maximum(1e-12, np.sum(sample_w))
    rs = np.random.RandomState(seed + 17)
    n = int(x_train.shape[0])
    target_n = int(max(1, n))

    # Without-replacement first; only use controlled replacement if candidates are insufficient.
    unique_n = int(min(target_n, n))
    sampled_unique_idx = rs.choice(np.arange(n), size=unique_n, replace=False, p=sample_p)
    used_replacement = False
    if unique_n < target_n:
        extra_n = int(target_n - unique_n)
        extra_idx = rs.choice(np.arange(n), size=extra_n, replace=True, p=sample_p)
        sampled_idx = np.concatenate([sampled_unique_idx, extra_idx], axis=0).astype(np.int64)
        used_replacement = True
    else:
        sampled_idx = sampled_unique_idx.astype(np.int64)
    rs.shuffle(sampled_idx)

    sampled_unique_count = int(np.unique(sampled_idx).shape[0])
    sampled_dup_ratio = float(1.0 - sampled_unique_count / max(1, int(sampled_idx.shape[0])))

    return {
        "complexity": complexity,
        "complexity_bin": comp_bin.astype(np.int64),
        "rf_bin": rf_bin.astype(np.int64),
        "doa_bin": doa_bin.astype(np.int64),
        "pri_bin": pri_bin.astype(np.int64),
        "domain_bin": domain_bin.astype(np.int64),
        "majority_label": majority.astype(np.int64),
        "sampled_idx": sampled_idx,
        "sampled_target_n": np.array([target_n], dtype=np.int64),
        "sampled_unique_n": np.array([sampled_unique_count], dtype=np.int64),
        "sampled_unique_ratio": np.array([1.0 - sampled_dup_ratio], dtype=np.float32),
        "sampled_duplicate_ratio": np.array([sampled_dup_ratio], dtype=np.float32),
        "sampling_with_replacement": np.array([1 if used_replacement else 0], dtype=np.int64),
        "complexity_edges": comp_edges.astype(np.float32),
        "rf_edges": rf_edges.astype(np.float32),
        "doa_edges": doa_edges.astype(np.float32),
        "pri_edges": pri_edges.astype(np.float32),
    }

def _read_txt_file(path: Path) -> pd.DataFrame:
    cols = ["TOA", "RF", "PW", "PA", "DOA", "TAG"]
    return pd.read_csv(path, sep=r"\s+", names=cols)


def _sort_key_num(path: Path) -> int:
    m = re.findall(r"\d+", path.name)
    return int(m[-1]) if m else 0


def _load_dfs_from_dirs(train_data_dir: Path, test_data_dir: Path):
    train_files = sorted(train_data_dir.glob("*.txt"), key=_sort_key_num)
    test_files = sorted(test_data_dir.glob("*.txt"), key=_sort_key_num)
    if len(train_files) < 12:
        raise RuntimeError(f"train_data_dir expects >=12 txt files, got {len(train_files)}: {train_data_dir}")
    if len(test_files) < 1:
        raise RuntimeError(f"test_data_dir expects >=1 txt files, got {len(test_files)}: {test_data_dir}")
    df_list = [_read_txt_file(p) for p in train_files[:12]]
    test_df_list = [_read_txt_file(p) for p in test_files]
    return df_list, test_df_list


def _sanitize_n_jobs(n_jobs: int) -> int:
    nj = int(n_jobs)
    if nj == -1:
        return -1
    if nj <= 0:
        return 1
    return nj


def _maybe_patch_joblib_parallel(module, backend: str) -> None:
    b = str(backend).strip().lower()
    if b != "threading":
        return
    try:
        import joblib
    except Exception:
        return
    # Keep baseline files untouched; patch runtime backend in this process only.
    module.Parallel = partial(joblib.Parallel, prefer="threads")


def _generate_windows(
    seed: int,
    train_data_dir: str = None,
    test_data_dir: str = None,
    train_rounds: int = 1,
    valid_rounds: int = 1,
    data_build_backend: str = "threading",
    data_n_jobs: int = -1,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    paths = resolve_paths()
    ensure_in_path(paths.baseline_root)
    import random

    random.seed(seed)
    np.random.seed(seed)

    import mix_data_pos_all as mixmod

    _maybe_patch_joblib_parallel(mixmod, backend=data_build_backend)
    data_n_jobs = _sanitize_n_jobs(data_n_jobs)
    WINDOW_SIZE = mixmod.WINDOW_SIZE
    mix_data_gen = mixmod.mix_data_gen
    read_dfs = mixmod.read_dfs
    target_domain_data_gen = mixmod.target_domain_data_gen
    to_dict = mixmod.to_dict

    if train_data_dir and test_data_dir:
        df_list, test_df_list = _load_dfs_from_dirs(Path(train_data_dir), Path(test_data_dir))
    else:
        df_list, test_df_list = read_dfs()
    train_rounds = int(max(1, train_rounds))
    valid_rounds = int(max(1, valid_rounds))
    d_train = []
    d_valid = []
    for r in range(train_rounds):
        round_seed = int(seed + 101 * (r + 1))
        random.seed(round_seed)
        np.random.seed(round_seed)
        d_train.extend(mix_data_gen(df_list, TRAIN_SIZE1, TRAIN_SIZE2, data_n_jobs, True))
    for r in range(valid_rounds):
        round_seed = int(seed + 131 * (r + 1))
        random.seed(round_seed)
        np.random.seed(round_seed)
        d_valid.extend(mix_data_gen(df_list, VALID_SIZE1, VALID_SIZE2, data_n_jobs, True))
    d_testing_loader_mini = target_domain_data_gen(test_df_list[2], TESTING_MINI_SIZE1, TESTING_MINI_SIZE2, data_n_jobs)
    d_targetmini = target_domain_data_gen(test_df_list[2], TARGETMINI_SIZE1, TARGETMINI_SIZE2, data_n_jobs)

    test_windows = []
    for test_df in test_df_list:
        for i in range(0, test_df.shape[0] - WINDOW_SIZE, WINDOW_SIZE):
            m2, m3 = to_dict(test_df.iloc[i : i + WINDOW_SIZE, :])
            test_windows.append([m2, m3])

    def make_data(samples):
        x = np.array([i[0] for i in samples], dtype=np.float32)
        y = np.array([i[-1] for i in samples], dtype=np.int64) - 1
        return x, y

    return {
        "train": make_data(d_train),
        "valid": make_data(d_valid),
        "testing_loader_mini": make_data(d_testing_loader_mini),
        "targetmini": make_data(d_targetmini),
        "testing_loader": make_data(test_windows),
    }


def _generate_train_windows_only(
    seed: int,
    train_data_dir: str = None,
    test_data_dir: str = None,
    train_rounds: int = 1,
    data_build_backend: str = "threading",
    data_n_jobs: int = -1,
) -> Tuple[np.ndarray, np.ndarray]:
    paths = resolve_paths()
    ensure_in_path(paths.baseline_root)
    import random

    random.seed(seed)
    np.random.seed(seed)

    import mix_data_pos_all as mixmod

    _maybe_patch_joblib_parallel(mixmod, backend=data_build_backend)
    data_n_jobs = _sanitize_n_jobs(data_n_jobs)
    mix_data_gen = mixmod.mix_data_gen
    read_dfs = mixmod.read_dfs

    if train_data_dir and test_data_dir:
        df_list, _ = _load_dfs_from_dirs(Path(train_data_dir), Path(test_data_dir))
    else:
        df_list, _ = read_dfs()

    train_rounds = int(max(1, train_rounds))
    d_train = []
    for r in range(train_rounds):
        round_seed = int(seed + 101 * (r + 1))
        random.seed(round_seed)
        np.random.seed(round_seed)
        d_train.extend(mix_data_gen(df_list, TRAIN_SIZE1, TRAIN_SIZE2, data_n_jobs, True))

    x = np.array([i[0] for i in d_train], dtype=np.float32)
    y = np.array([i[-1] for i in d_train], dtype=np.int64) - 1
    return x, y


def _fit_prior_model(
    train_x: np.ndarray,
    train_y_major: np.ndarray,
    seed: int,
    n_neighbors: int = 30,
    min_dist: float = 0.05,
    min_cluster_size_floor: int = 20,
    min_cluster_size_scale: float = 1.0,
    min_samples_floor: int = 2,
    min_samples_scale: float = 0.35,
    cluster_selection_method: str = "eom",
    umap_seeded: bool = True,
    umap_n_jobs: int = 1,
    hdbscan_core_dist_n_jobs: int = 1,
):
    from umap import UMAP
    import hdbscan

    n_samples = int(train_x.shape[0])
    if n_samples <= 2:
        raise RuntimeError(f"not enough windows to fit prior model: {n_samples}")

    n_neighbors_eff = int(min(max(2, n_neighbors), max(2, n_samples - 1)))
    n_comp = int(min(10, max(2, train_x.shape[1] // 2)))
    umap_seeded = bool(umap_seeded)
    umap_n_jobs_eff = int(umap_n_jobs)
    umap_random_state = int(seed) if umap_seeded else None
    # UMAP enforces single-thread when random_state is fixed.
    if umap_random_state is not None:
        umap_n_jobs_eff = 1

    umap_model = UMAP(
        n_neighbors=n_neighbors_eff,
        min_dist=float(min_dist),
        n_components=n_comp,
        metric="euclidean",
        n_jobs=umap_n_jobs_eff,
        random_state=umap_random_state,
    )
    z_train = umap_model.fit_transform(train_x)
    base_mcs = float(np.sqrt(max(20, z_train.shape[0])))
    min_cluster_size = int(max(float(min_cluster_size_floor), float(min_cluster_size_scale) * base_mcs))
    min_cluster_size = int(min(max(2, min_cluster_size), max(2, z_train.shape[0])))
    min_samples_raw = max(float(min_samples_floor), float(min_samples_scale) * float(min_cluster_size))
    min_samples = int(min(max(2, min_samples_raw), max(2, z_train.shape[0] - 1)))
    hdbscan_kwargs = {
        "min_cluster_size": min_cluster_size,
        "min_samples": min_samples,
        "prediction_data": True,
        "cluster_selection_method": str(cluster_selection_method),
    }
    if int(hdbscan_core_dist_n_jobs) != 0:
        hdbscan_kwargs["core_dist_n_jobs"] = int(hdbscan_core_dist_n_jobs)
    try:
        clusterer = hdbscan.HDBSCAN(**hdbscan_kwargs)
    except TypeError:
        # Older hdbscan versions may not accept core_dist_n_jobs.
        hdbscan_kwargs.pop("core_dist_n_jobs", None)
        clusterer = hdbscan.HDBSCAN(**hdbscan_kwargs)
    train_cluster = clusterer.fit_predict(z_train)

    n_clusters = int(max(0, np.max(train_cluster) + 1))
    class_prob = np.full((n_clusters, NUM_CLASSES), 1.0 / NUM_CLASSES, dtype=np.float32)
    for cid in range(n_clusters):
        idx = np.where(train_cluster == cid)[0]
        if idx.size <= 0:
            continue
        counts = np.bincount(train_y_major[idx], minlength=NUM_CLASSES).astype(np.float32)
        class_prob[cid] = counts / np.maximum(1.0, np.sum(counts))
    largest_cluster_ratio = 0.0
    if z_train.shape[0] > 0:
        # HDBSCAN uses -1 for noise; map it to a dedicated non-negative bucket for bincount.
        cluster_ids = np.asarray(train_cluster, dtype=np.int64)
        cluster_ids = np.where(cluster_ids < 0, n_clusters, cluster_ids)
        cnt = np.bincount(cluster_ids, minlength=n_clusters + 1)
        largest_cluster_ratio = float(np.max(cnt) / max(1, int(np.sum(cnt))))
    return umap_model, clusterer, class_prob, largest_cluster_ratio


def _predict_priors(x_scaled: np.ndarray, umap_model, clusterer, class_prob: np.ndarray) -> Dict[str, np.ndarray]:
    import hdbscan

    n = int(x_scaled.shape[0])
    z = umap_model.transform(x_scaled)
    labels, strengths = hdbscan.approximate_predict(clusterer, z)
    if class_prob.shape[0] > 0:
        memb = hdbscan.membership_vector(clusterer, z).astype(np.float32)
        prior_vec = np.matmul(memb, class_prob).astype(np.float32)
    else:
        prior_vec = np.full((n, NUM_CLASSES), 1.0 / NUM_CLASSES, dtype=np.float32)

    prior_vec = np.where(np.isfinite(prior_vec), prior_vec, 0.0).astype(np.float32)
    row_sum = np.sum(prior_vec, axis=1, keepdims=True)
    bad = row_sum.squeeze(-1) <= 1e-8
    prior_vec[bad] = 1.0 / NUM_CLASSES
    row_sum = np.sum(prior_vec, axis=1, keepdims=True)
    prior_vec = prior_vec / np.maximum(row_sum, 1e-8)

    conf_thr = float((1.0 / NUM_CLASSES) + 0.02)
    all_noise = ((labels < 0) | (strengths < 0.05)).astype(np.float32)
    prior_conf = np.max(prior_vec, axis=1).astype(np.float32)
    prior_ent = normalized_entropy(prior_vec).astype(np.float32)
    prior_margin = top2_margin(prior_vec).astype(np.float32)
    fallback = ((all_noise > 0.5) | (prior_ent > 0.98) | (prior_conf < conf_thr)).astype(np.float32)
    if np.any(fallback > 0.5):
        prior_vec[fallback > 0.5] = 1.0 / NUM_CLASSES
        prior_vec = prior_vec / np.maximum(np.sum(prior_vec, axis=1, keepdims=True), 1e-8)
        # Keep derived stats strictly synchronized with final prior_vec used downstream.
        prior_conf = np.max(prior_vec, axis=1).astype(np.float32)
        prior_ent = normalized_entropy(prior_vec).astype(np.float32)
        prior_margin = top2_margin(prior_vec).astype(np.float32)
        fallback = ((all_noise > 0.5) | (prior_ent > 0.98) | (prior_conf < conf_thr)).astype(np.float32)

    return {
        "prior_vec": prior_vec.astype(np.float32),
        "prior_confidence": prior_conf,
        "prior_entropy": prior_ent,
        "prior_margin": prior_margin,
        "all_noise_flag": all_noise,
        "fallback_flag": fallback,
    }


def _prior_eval_stats(prior_vec: np.ndarray, majority: np.ndarray) -> Dict[str, float]:
    if prior_vec.shape[0] <= 0:
        return {
            "nll": 0.0,
            "acc": 0.0,
            "conf_mean": 0.0,
            "entropy_mean": 0.0,
            "margin_mean": 0.0,
        }
    y = np.asarray(majority, dtype=np.int64).reshape(-1)
    p = np.asarray(prior_vec, dtype=np.float32)
    p = np.clip(p, 1e-8, 1.0)
    p = p / np.maximum(1e-8, np.sum(p, axis=1, keepdims=True))
    idx = np.arange(p.shape[0], dtype=np.int64)
    nll = float(-np.mean(np.log(np.clip(p[idx, y], 1e-8, 1.0))))
    pred = np.argmax(p, axis=1)
    acc = float(np.mean(pred == y))
    conf = float(np.mean(np.max(p, axis=1)))
    ent = float(np.mean(normalized_entropy(p)))
    margin = float(np.mean(top2_margin(p)))
    return {
        "nll": nll,
        "acc": acc,
        "conf_mean": conf,
        "entropy_mean": ent,
        "margin_mean": margin,
    }


def _prior_pack_objective(prior_pack: Dict[str, np.ndarray], majority: np.ndarray, largest_cluster_ratio: float) -> Dict[str, float]:
    s = _prior_eval_stats(prior_pack["prior_vec"], majority)
    fallback_ratio = float(np.mean(prior_pack["fallback_flag"]))
    # Lower objective is better; balances fit, confidence, entropy and collapse risk.
    objective = (
        1.00 * s["nll"]
        - 0.45 * s["acc"]
        - 0.20 * s["margin_mean"]
        - 0.10 * s["conf_mean"]
        + 0.35 * s["entropy_mean"]
        + 0.80 * fallback_ratio
        + 0.25 * max(0.0, float(largest_cluster_ratio) - 0.88)
    )
    return {
        **s,
        "fallback_ratio": fallback_ratio,
        "largest_cluster_ratio": float(largest_cluster_ratio),
        "objective": float(objective),
    }


def _aggregate_prior_objective(
    priors_by_split: Dict[str, Dict[str, np.ndarray]],
    split_features: Dict[str, Dict[str, np.ndarray]],
    tune_splits: list,
    largest_cluster_ratio: float,
) -> Dict:
    valid_splits = [s for s in tune_splits if s in priors_by_split and s in split_features and int(priors_by_split[s]["prior_vec"].shape[0]) > 0]
    if len(valid_splits) <= 0:
        return {
            "objective": float("inf"),
            "by_split": {},
            "used_splits": [],
        }
    split_stats = {}
    objs = []
    for s in valid_splits:
        st = _prior_pack_objective(
            prior_pack=priors_by_split[s],
            majority=split_features[s]["majority"],
            largest_cluster_ratio=largest_cluster_ratio,
        )
        split_stats[s] = st
        objs.append(float(st["objective"]))
    return {
        "objective": float(np.mean(objs)),
        "by_split": split_stats,
        "used_splits": valid_splits,
    }


def _prior_tune_candidates(n_fit: int) -> list:
    # Repair mode: tighten search space to avoid over-merged/flat priors.
    if bool(int(os.getenv("STAGE1_AUTOTUNE_CONSERVATIVE_CANDIDATES", "0"))):
        return [
            {"n_neighbors": 15, "min_dist": 0.00, "min_cluster_size_floor": 8,  "min_cluster_size_scale": 0.45, "min_samples_floor": 2, "min_samples_scale": 0.35, "cluster_selection_method": "eom"},
            {"n_neighbors": 15, "min_dist": 0.03, "min_cluster_size_floor": 10, "min_cluster_size_scale": 0.55, "min_samples_floor": 2, "min_samples_scale": 0.40, "cluster_selection_method": "eom"},
            {"n_neighbors": 18, "min_dist": 0.02, "min_cluster_size_floor": 10, "min_cluster_size_scale": 0.60, "min_samples_floor": 2, "min_samples_scale": 0.40, "cluster_selection_method": "eom"},
            {"n_neighbors": 24, "min_dist": 0.01, "min_cluster_size_floor": 12, "min_cluster_size_scale": 0.60, "min_samples_floor": 2, "min_samples_scale": 0.45, "cluster_selection_method": "eom"},
            {"n_neighbors": 24, "min_dist": 0.05, "min_cluster_size_floor": 12, "min_cluster_size_scale": 0.75, "min_samples_floor": 2, "min_samples_scale": 0.50, "cluster_selection_method": "eom"},
            {"n_neighbors": 30, "min_dist": 0.02, "min_cluster_size_floor": 12, "min_cluster_size_scale": 0.80, "min_samples_floor": 2, "min_samples_scale": 0.45, "cluster_selection_method": "eom"},
            {"n_neighbors": 30, "min_dist": 0.05, "min_cluster_size_floor": 12, "min_cluster_size_scale": 0.75, "min_samples_floor": 2, "min_samples_scale": 0.50, "cluster_selection_method": "leaf"},
        ]

    if n_fit < 4000:
        n_neighbors_pool = [12, 18, 24]
    elif n_fit < 10000:
        n_neighbors_pool = [15, 24, 32]
    else:
        n_neighbors_pool = [18, 30, 42]
    base = [
        {"n_neighbors": n_neighbors_pool[0], "min_dist": 0.00, "min_cluster_size_floor": 8, "min_cluster_size_scale": 0.45, "min_samples_floor": 2, "min_samples_scale": 0.35, "cluster_selection_method": "eom"},
        {"n_neighbors": n_neighbors_pool[0], "min_dist": 0.03, "min_cluster_size_floor": 10, "min_cluster_size_scale": 0.55, "min_samples_floor": 2, "min_samples_scale": 0.40, "cluster_selection_method": "eom"},
        {"n_neighbors": n_neighbors_pool[1], "min_dist": 0.01, "min_cluster_size_floor": 12, "min_cluster_size_scale": 0.60, "min_samples_floor": 2, "min_samples_scale": 0.45, "cluster_selection_method": "eom"},
        {"n_neighbors": n_neighbors_pool[1], "min_dist": 0.05, "min_cluster_size_floor": 12, "min_cluster_size_scale": 0.75, "min_samples_floor": 2, "min_samples_scale": 0.50, "cluster_selection_method": "eom"},
        {"n_neighbors": n_neighbors_pool[2], "min_dist": 0.02, "min_cluster_size_floor": 12, "min_cluster_size_scale": 0.80, "min_samples_floor": 2, "min_samples_scale": 0.45, "cluster_selection_method": "eom"},
        {"n_neighbors": n_neighbors_pool[2], "min_dist": 0.08, "min_cluster_size_floor": 16, "min_cluster_size_scale": 0.95, "min_samples_floor": 2, "min_samples_scale": 0.55, "cluster_selection_method": "eom"},
        {"n_neighbors": n_neighbors_pool[1], "min_dist": 0.02, "min_cluster_size_floor": 10, "min_cluster_size_scale": 0.60, "min_samples_floor": 2, "min_samples_scale": 0.40, "cluster_selection_method": "leaf"},
        {"n_neighbors": n_neighbors_pool[2], "min_dist": 0.05, "min_cluster_size_floor": 12, "min_cluster_size_scale": 0.75, "min_samples_floor": 2, "min_samples_scale": 0.50, "cluster_selection_method": "leaf"},
    ]
    return base


def _fit_prior_with_optional_autotune(
    scaled: Dict[str, np.ndarray],
    split_features: Dict[str, Dict[str, np.ndarray]],
    prior_fit_splits: list,
    tune_splits: list,
    seed: int,
    enable_autotune: bool,
    umap_seeded: bool = True,
    umap_n_jobs: int = 1,
    hdbscan_core_dist_n_jobs: int = 1,
):
    x_fit = np.concatenate([scaled[s] for s in prior_fit_splits], axis=0).astype(np.float32)
    y_fit = np.concatenate([split_features[s]["majority"] for s in prior_fit_splits], axis=0).astype(np.int64)

    if not enable_autotune:
        umap_model, clusterer, class_prob, lcr = _fit_prior_model(
            x_fit,
            y_fit,
            seed,
            umap_seeded=bool(umap_seeded),
            umap_n_jobs=int(umap_n_jobs),
            hdbscan_core_dist_n_jobs=int(hdbscan_core_dist_n_jobs),
        )
        priors_tune = {s: _predict_priors(scaled[s], umap_model, clusterer, class_prob) for s in tune_splits if s in scaled}
        summary = _aggregate_prior_objective(priors_tune, split_features, tune_splits, lcr)
        diag = {
            "active": False,
            "selected_params": {
                "n_neighbors": 30,
                "min_dist": 0.05,
                "min_cluster_size_floor": 20,
                "min_cluster_size_scale": 1.0,
                "min_samples_floor": 2,
                "min_samples_scale": 0.35,
                "cluster_selection_method": "eom",
            },
            "tune_splits": summary["used_splits"],
            "best_objective": float(summary["objective"]),
            "tune_summary": summary["by_split"],
            "leaderboard": [],
            "runtime": {
                "umap_seeded": bool(umap_seeded),
                "umap_n_jobs": int(umap_n_jobs),
                "hdbscan_core_dist_n_jobs": int(hdbscan_core_dist_n_jobs),
            },
        }
        return umap_model, clusterer, class_prob, lcr, diag

    candidates = _prior_tune_candidates(int(x_fit.shape[0]))
    best_any = None
    candidate_states = {}
    leaderboard = []
    constraint_enable = bool(int(os.getenv("STAGE1_AUTOTUNE_CONSTRAINT_ENABLE", "1")))
    constraint_lcr_max = float(os.getenv("STAGE1_AUTOTUNE_MAX_LCR", "0.94"))
    constraint_mini_margin_min = float(os.getenv("STAGE1_AUTOTUNE_MINI_MARGIN_MIN", "0.10"))
    constraint_target_margin_min = float(os.getenv("STAGE1_AUTOTUNE_TARGET_MARGIN_MIN", "0.10"))
    uniform_top1_ref_mini = float(
        os.getenv("STAGE1_AUTOTUNE_UNIFORM_TOP1_REF_MINI", str(float(STAGE1_GATE_MAX_UNIFORM_MINI)))
    )
    uniform_top1_ref_target = float(
        os.getenv("STAGE1_AUTOTUNE_UNIFORM_TOP1_REF_TARGET", str(float(STAGE1_GATE_MAX_UNIFORM_TARGET)))
    )
    # Soft penalty (not hard filter): discourage target-side mode collapse while keeping candidate pool alive.
    uniform_penalty_w_mini = float(os.getenv("STAGE1_AUTOTUNE_UNIFORM_PENALTY_W_MINI", "1.20"))
    uniform_penalty_w_target = float(os.getenv("STAGE1_AUTOTUNE_UNIFORM_PENALTY_W_TARGET", "1.00"))
    for i, cand in enumerate(candidates):
        try:
            umap_model, clusterer, class_prob, lcr = _fit_prior_model(
                train_x=x_fit,
                train_y_major=y_fit,
                seed=seed + i * 13,
                n_neighbors=int(cand["n_neighbors"]),
                min_dist=float(cand["min_dist"]),
                min_cluster_size_floor=int(cand["min_cluster_size_floor"]),
                min_cluster_size_scale=float(cand["min_cluster_size_scale"]),
                min_samples_floor=int(cand["min_samples_floor"]),
                min_samples_scale=float(cand["min_samples_scale"]),
                cluster_selection_method=str(cand["cluster_selection_method"]),
                umap_seeded=bool(umap_seeded),
                umap_n_jobs=int(umap_n_jobs),
                hdbscan_core_dist_n_jobs=int(hdbscan_core_dist_n_jobs),
            )
            priors_tune = {s: _predict_priors(scaled[s], umap_model, clusterer, class_prob) for s in tune_splits if s in scaled}
            summary = _aggregate_prior_objective(priors_tune, split_features, tune_splits, lcr)
            tune_stats = summary.get("by_split", {})
            used_splits = summary.get("used_splits", [])
            needs_mini = "testing_loader_mini" in used_splits
            needs_target = "targetmini" in used_splits
            mini_margin = float(tune_stats.get("testing_loader_mini", {}).get("margin_mean", -1.0))
            target_margin = float(tune_stats.get("targetmini", {}).get("margin_mean", -1.0))
            mini_top1 = 1.0
            target_top1 = 1.0
            if needs_mini and "testing_loader_mini" in priors_tune:
                mini_top1 = float(
                    _prior_mode_stats(
                        priors_tune["testing_loader_mini"]["prior_vec"],
                        decimals=6,
                        topk=1,
                    )["top1_share"]
                )
            if needs_target and "targetmini" in priors_tune:
                target_top1 = float(
                    _prior_mode_stats(
                        priors_tune["targetmini"]["prior_vec"],
                        decimals=6,
                        topk=1,
                    )["top1_share"]
                )
            mini_top1_excess = max(0.0, mini_top1 - float(uniform_top1_ref_mini))
            target_top1_excess = max(0.0, target_top1 - float(uniform_top1_ref_target))
            uniform_top1_penalty = (
                float(uniform_penalty_w_mini) * float(mini_top1_excess)
                + float(uniform_penalty_w_target) * float(target_top1_excess)
            )
            mini_margin_deficit = (
                max(0.0, float(constraint_mini_margin_min) - float(mini_margin)) if needs_mini else 0.0
            )
            target_margin_deficit = (
                max(0.0, float(constraint_target_margin_min) - float(target_margin)) if needs_target else 0.0
            )
            violation_total = float(
                mini_top1_excess
                + target_top1_excess
                + mini_margin_deficit
                + target_margin_deficit
            )
            objective_base = float(summary["objective"])
            objective_penalized = float(objective_base + uniform_top1_penalty)
            constraint_checks = {
                "largest_cluster_ratio": float(lcr) <= float(constraint_lcr_max),
                "mini_margin": (not needs_mini) or (mini_margin >= float(constraint_mini_margin_min)),
                "target_margin": (not needs_target) or (target_margin >= float(constraint_target_margin_min)),
                "mini_uniform_top1": (not needs_mini) or (mini_top1 <= float(uniform_top1_ref_mini)),
                "target_uniform_top1": (not needs_target) or (target_top1 <= float(uniform_top1_ref_target)),
            }
            constraint_pass = all(constraint_checks.values())
            rec = {
                "candidate_id": int(i),
                "params": cand,
                "objective_base": objective_base,
                "uniform_top1_penalty": float(uniform_top1_penalty),
                "objective": objective_penalized,
                "largest_cluster_ratio": float(lcr),
                "mini_top1_share": float(mini_top1),
                "target_top1_share": float(target_top1),
                "tune_summary": summary["by_split"],
                "constraint_checks": constraint_checks,
                "constraint_pass": bool(constraint_pass),
                "violation_total": float(violation_total),
                "violation_detail": {
                    "mini_top1_excess": float(mini_top1_excess),
                    "target_top1_excess": float(target_top1_excess),
                    "mini_margin_deficit": float(mini_margin_deficit),
                    "target_margin_deficit": float(target_margin_deficit),
                },
                "status": "ok",
            }
            leaderboard.append(rec)
            candidate_states[int(i)] = {
                "objective": float(objective_penalized),
                "objective_base": float(objective_base),
                "uniform_top1_penalty": float(uniform_top1_penalty),
                "mini_top1_share": float(mini_top1),
                "target_top1_share": float(target_top1),
                "violation_total": float(violation_total),
                "umap_model": umap_model,
                "clusterer": clusterer,
                "class_prob": class_prob,
                "largest_cluster_ratio": float(lcr),
                "params": cand,
                "summary": summary,
            }
            if best_any is None or float(objective_penalized) < float(best_any["objective"]):
                best_any = {
                    "objective": float(objective_penalized),
                    "objective_base": objective_base,
                    "uniform_top1_penalty": float(uniform_top1_penalty),
                    "mini_top1_share": float(mini_top1),
                    "target_top1_share": float(target_top1),
                    "umap_model": umap_model,
                    "clusterer": clusterer,
                    "class_prob": class_prob,
                    "largest_cluster_ratio": float(lcr),
                    "params": cand,
                    "summary": summary,
                }
        except Exception as exc:
            leaderboard.append(
                {
                    "candidate_id": int(i),
                    "params": cand,
                    "status": "error",
                    "error": str(exc),
                }
            )

    if best_any is None:
        umap_model, clusterer, class_prob, lcr = _fit_prior_model(
            x_fit,
            y_fit,
            seed,
            umap_seeded=bool(umap_seeded),
            umap_n_jobs=int(umap_n_jobs),
            hdbscan_core_dist_n_jobs=int(hdbscan_core_dist_n_jobs),
        )
        priors_tune = {s: _predict_priors(scaled[s], umap_model, clusterer, class_prob) for s in tune_splits if s in scaled}
        summary = _aggregate_prior_objective(priors_tune, split_features, tune_splits, lcr)
        diag = {
            "active": True,
            "selected_params": {
                "n_neighbors": 30,
                "min_dist": 0.05,
                "min_cluster_size_floor": 20,
                "min_cluster_size_scale": 1.0,
                "min_samples_floor": 2,
                "min_samples_scale": 0.35,
                "cluster_selection_method": "eom",
            },
            "tune_splits": summary["used_splits"],
            "best_objective": float(summary["objective"]),
            "tune_summary": summary["by_split"],
            "leaderboard": leaderboard,
            "fallback_to_default": True,
            "runtime": {
                "umap_seeded": bool(umap_seeded),
                "umap_n_jobs": int(umap_n_jobs),
                "hdbscan_core_dist_n_jobs": int(hdbscan_core_dist_n_jobs),
            },
        }
        return umap_model, clusterer, class_prob, lcr, diag

    leaderboard_ok = [x for x in leaderboard if x.get("status") == "ok"]
    leaderboard_ok = sorted(leaderboard_ok, key=lambda z: float(z["objective"]))
    selected = best_any
    selected_source = "penalized_unconstrained"
    fallback_to_violation_selector = False
    if constraint_enable:
        feasible = [rec for rec in leaderboard_ok if bool(rec.get("constraint_pass", False))]
        if len(feasible) > 0:
            feasible = sorted(
                feasible,
                key=lambda rec: (
                    float(rec.get("objective_base", float("inf"))),
                    float(rec.get("objective", float("inf"))),
                    int(rec.get("candidate_id", 10**9)),
                ),
            )
            selected = candidate_states[int(feasible[0]["candidate_id"])]
            selected_source = "feasible_min_objective_base"
        else:
            fallback_to_violation_selector = True
            viol = sorted(
                leaderboard_ok,
                key=lambda rec: (
                    float(rec.get("violation_total", float("inf"))),
                    float(rec.get("objective_base", float("inf"))),
                    float(rec.get("objective", float("inf"))),
                    int(rec.get("candidate_id", 10**9)),
                ),
            )
            selected = candidate_states[int(viol[0]["candidate_id"])]
            selected_source = "min_violation_then_objective_base"
    diag = {
        "active": True,
        "selected_params": selected["params"],
        "tune_splits": selected["summary"]["used_splits"],
        "best_objective": float(selected["objective"]),
        "best_objective_base": float(selected.get("objective_base", selected["objective"])),
        "selected_uniform_top1_penalty": float(selected.get("uniform_top1_penalty", 0.0)),
        "selected_top1_share": {
            "testing_loader_mini": float(selected.get("mini_top1_share", 0.0)),
            "targetmini": float(selected.get("target_top1_share", 0.0)),
        },
        "tune_summary": selected["summary"]["by_split"],
        "leaderboard": leaderboard_ok[:6],
        "constraint": {
            "enabled": bool(constraint_enable),
            "max_largest_cluster_ratio": float(constraint_lcr_max),
            "min_mini_margin": float(constraint_mini_margin_min),
            "min_target_margin": float(constraint_target_margin_min),
            "max_mini_top1_share": float(uniform_top1_ref_mini),
            "max_target_top1_share": float(uniform_top1_ref_target),
            "selection_rule": "feasible_min_objective_base_else_min_violation_then_objective_base",
            "selected_source": selected_source,
            "fallback_to_unconstrained": bool(fallback_to_violation_selector),
            "fallback_to_violation_selector": bool(fallback_to_violation_selector),
            "selected_violation_total": float(selected.get("violation_total", 0.0)),
        },
        "uniform_top1_penalty": {
            "active": True,
            "ref_mini_top1_share": float(uniform_top1_ref_mini),
            "ref_target_top1_share": float(uniform_top1_ref_target),
            "weight_mini": float(uniform_penalty_w_mini),
            "weight_target": float(uniform_penalty_w_target),
        },
        "runtime": {
            "umap_seeded": bool(umap_seeded),
            "umap_n_jobs": int(umap_n_jobs),
            "hdbscan_core_dist_n_jobs": int(hdbscan_core_dist_n_jobs),
        },
    }
    return (
        selected["umap_model"],
        selected["clusterer"],
        selected["class_prob"],
        selected["largest_cluster_ratio"],
        diag,
    )


def _apply_prior_transform(prior_vec: np.ndarray, temp: float, class_weight: np.ndarray, class_power: float) -> np.ndarray:
    p = np.asarray(prior_vec, dtype=np.float32)
    p = np.clip(p, 1e-8, 1.0)
    p = p / np.maximum(1e-8, np.sum(p, axis=1, keepdims=True))
    logits = np.log(p) / max(1e-6, float(temp))
    logits = logits - np.max(logits, axis=1, keepdims=True)
    q = np.exp(logits).astype(np.float32)
    q = q / np.maximum(1e-8, np.sum(q, axis=1, keepdims=True))
    if float(class_power) > 1e-8:
        w = np.power(np.asarray(class_weight, dtype=np.float32), float(class_power)).reshape(1, -1)
        q = q * w
        q = q / np.maximum(1e-8, np.sum(q, axis=1, keepdims=True))
    return q.astype(np.float32)


def _fit_prior_calibration(
    priors: Dict[str, Dict[str, np.ndarray]],
    split_features: Dict[str, Dict[str, np.ndarray]],
    calib_splits: list,
    enable: bool,
) -> Dict:
    valid_splits = [s for s in calib_splits if s in priors and s in split_features and int(priors[s]["prior_vec"].shape[0]) > 0]
    if (not enable) or len(valid_splits) <= 0:
        return {
            "active": False,
            "calib_splits": valid_splits,
            "selected_temp": 1.0,
            "selected_class_power": 0.0,
            "selected_objective": 0.0,
            "leaderboard": [],
        }

    all_y = np.concatenate([split_features[s]["majority"] for s in valid_splits], axis=0).astype(np.int64)
    cls_cnt = np.bincount(all_y, minlength=NUM_CLASSES).astype(np.float64)
    cls_freq = cls_cnt / max(1.0, np.sum(cls_cnt))
    inv_w = 1.0 / np.sqrt(np.maximum(1e-6, cls_freq))
    inv_w = inv_w / max(1e-8, np.mean(inv_w))
    class_weight = inv_w.astype(np.float32)

    temp_grid = [0.70, 0.85, 1.00, 1.15, 1.30, 1.60, 2.00]
    power_grid = [0.0, 0.15, 0.30, 0.45]
    best = None
    leaderboard = []
    for temp in temp_grid:
        for power in power_grid:
            scores = []
            split_stats = {}
            for s in valid_splits:
                q = _apply_prior_transform(priors[s]["prior_vec"], temp=temp, class_weight=class_weight, class_power=power)
                st = _prior_eval_stats(q, split_features[s]["majority"])
                split_stats[s] = st
                scores.append(float(st["nll"]))
            obj = float(np.mean(scores))
            rec = {
                "temp": float(temp),
                "class_power": float(power),
                "objective_nll": obj,
                "by_split": split_stats,
            }
            leaderboard.append(rec)
            if best is None or obj < float(best["objective_nll"]):
                best = rec

    if best is None:
        return {
            "active": True,
            "calib_splits": valid_splits,
            "selected_temp": 1.0,
            "selected_class_power": 0.0,
            "selected_objective": 0.0,
            "class_weight": class_weight.tolist(),
            "leaderboard": [],
        }

    margin_safe_min_mini = 0.105
    margin_safe_min_target = 0.105
    nll_tie_tol = 0.003
    needs_mini = "testing_loader_mini" in valid_splits
    needs_target = "targetmini" in valid_splits

    def _margin_safe(rec: Dict) -> bool:
        by_split = rec.get("by_split", {})
        mini_margin = float(by_split.get("testing_loader_mini", {}).get("margin_mean", -1.0))
        target_margin = float(by_split.get("targetmini", {}).get("margin_mean", -1.0))
        mini_ok = (not needs_mini) or (mini_margin >= float(margin_safe_min_mini))
        target_ok = (not needs_target) or (target_margin >= float(margin_safe_min_target))
        return bool(mini_ok and target_ok)

    for rec in leaderboard:
        rec["margin_safe"] = bool(_margin_safe(rec))

    safe_candidates = [rec for rec in leaderboard if rec.get("margin_safe", False)]
    selection_reason = "min_objective_safe"
    if len(safe_candidates) > 0:
        best_safe_obj = min(float(rec["objective_nll"]) for rec in safe_candidates)
        near_ties = [rec for rec in safe_candidates if float(rec["objective_nll"]) <= best_safe_obj + float(nll_tie_tol)]
        prefer_cool = [rec for rec in near_ties if float(rec.get("temp", 9.0)) <= 1.0 + 1e-8]
        select_pool = prefer_cool if len(prefer_cool) > 0 else near_ties
        best = sorted(
            select_pool,
            key=lambda rec: (
                float(rec["objective_nll"]),
                float(abs(float(rec["temp"]) - 1.0)),
                float(rec["temp"]),
                float(rec["class_power"]),
            ),
        )[0]
        if len(prefer_cool) > 0 and float(best.get("temp", 9.0)) <= 1.0 + 1e-8:
            selection_reason = "near_tie_prefer_temp_le_1.0"
    else:
        # Hard fallback: avoid over-smoothing when all candidates violate margin safety.
        fallback = next(
            (
                rec
                for rec in leaderboard
                if abs(float(rec.get("temp", -9.0)) - 1.0) <= 1e-8 and abs(float(rec.get("class_power", -9.0)) - 0.0) <= 1e-8
            ),
            None,
        )
        if fallback is None:
            split_stats = {}
            scores = []
            for s in valid_splits:
                q = _apply_prior_transform(priors[s]["prior_vec"], temp=1.0, class_weight=class_weight, class_power=0.0)
                st = _prior_eval_stats(q, split_features[s]["majority"])
                split_stats[s] = st
                scores.append(float(st["nll"]))
            fallback = {
                "temp": 1.0,
                "class_power": 0.0,
                "objective_nll": float(np.mean(scores)),
                "by_split": split_stats,
                "margin_safe": bool(_margin_safe({"by_split": split_stats})),
            }
            leaderboard.append(fallback)
        best = fallback
        selection_reason = "forced_fallback_temp1.0_power0.0_no_safe_candidate"

    leaderboard = sorted(leaderboard, key=lambda z: float(z["objective_nll"]))
    return {
        "active": True,
        "calib_splits": valid_splits,
        "selected_temp": float(best["temp"]),
        "selected_class_power": float(best["class_power"]),
        "selected_objective": float(best["objective_nll"]),
        "class_weight": class_weight.tolist(),
        "leaderboard": leaderboard[:8],
        "selected_by_split": best["by_split"],
        "margin_safety": {
            "min_mini_margin": float(margin_safe_min_mini),
            "min_target_margin": float(margin_safe_min_target),
            "nll_tie_tolerance": float(nll_tie_tol),
            "safe_candidate_count": int(len(safe_candidates)),
            "selection_reason": selection_reason,
        },
    }


def _apply_prior_calibration_inplace(
    priors: Dict[str, Dict[str, np.ndarray]],
    calib_diag: Dict,
) -> None:
    if not bool(calib_diag.get("active", False)):
        return
    temp = float(calib_diag.get("selected_temp", 1.0))
    power = float(calib_diag.get("selected_class_power", 0.0))
    class_weight = np.asarray(calib_diag.get("class_weight", [1.0] * NUM_CLASSES), dtype=np.float32)
    if class_weight.shape[0] != NUM_CLASSES:
        class_weight = np.ones((NUM_CLASSES,), dtype=np.float32)

    for split in priors.keys():
        q = _apply_prior_transform(priors[split]["prior_vec"], temp=temp, class_weight=class_weight, class_power=power)
        priors[split]["prior_vec"] = q.astype(np.float32)
        _refresh_prior_metrics(priors[split])


def _split_summary(name: str, inputs: np.ndarray, targets: np.ndarray) -> Dict:
    majors = np.array([_majority_label(t) for t in targets], dtype=np.int64)
    cnt = np.bincount(majors, minlength=NUM_CLASSES)
    return {
        "split": name,
        "n_windows": int(inputs.shape[0]),
        "class_support": np.where(np.bincount(targets.reshape(-1), minlength=NUM_CLASSES) > 0)[0].astype(int).tolist(),
        "majority_count": {str(i): int(v) for i, v in enumerate(cnt.tolist())},
        "majority_ratio": {str(i): float(v / max(1, int(inputs.shape[0]))) for i, v in enumerate(cnt.tolist())},
    }


def _duplicates_report(x: np.ndarray) -> Dict[str, float]:
    n_all = int(x.shape[0])
    stride = max(1, int(AUDIT_SAMPLE_STRIDE))
    fp_full = x[:, ::stride, :].reshape(n_all, -1).astype(np.float32)
    if n_all > 3000:
        rs = np.random.RandomState(3407)
        idx = rs.choice(np.arange(n_all), size=3000, replace=False)
        fp = fp_full[idx]
    else:
        fp = fp_full
    hashes = np.array([hash(v.tobytes()) for v in fp], dtype=np.int64)
    exact_dup = int(fp.shape[0] - np.unique(hashes).shape[0])
    nn = NearestNeighbors(n_neighbors=min(2, fp.shape[0]), metric="euclidean").fit(fp)
    d, _ = nn.kneighbors(fp)
    d1 = d[:, 1] if d.shape[1] > 1 else np.zeros((fp.shape[0],), dtype=np.float32)
    thr = float(np.quantile(d1, NEAR_DUP_QUANTILE))
    near_ratio = float(np.mean(d1 <= thr))
    return {
        "sample_size": int(fp.shape[0]),
        "exact_duplicate_windows": exact_dup,
        "near_duplicate_ratio": near_ratio,
        "near_duplicate_threshold": thr,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage1 prior build with robust features and train stratified resampling")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--force", action="store_true", default=False)
    parser.add_argument("--train_data_dir", type=str, default=None, help="optional versioned train data dir")
    parser.add_argument("--test_data_dir", type=str, default=None, help="optional versioned test data dir")
    parser.add_argument("--strict_quality_gate", type=int, default=1, choices=[0, 1])
    parser.add_argument("--use_valid_for_prior_fit", type=int, default=PRIOR_FIT_USE_VALID, choices=[0, 1])
    parser.add_argument("--use_valid_for_robust_stats", type=int, default=ROBUST_STATS_USE_VALID, choices=[0, 1])
    parser.add_argument("--prior_autotune", type=int, default=1, choices=[0, 1])
    parser.add_argument("--prior_calibrate", type=int, default=1, choices=[0, 1])
    parser.add_argument("--prior_tune_use_target", type=int, default=1, choices=[0, 1])
    parser.add_argument("--prior_tune_use_testing_loader", type=int, default=0, choices=[0, 1])
    parser.add_argument("--use_target_for_weakzone_ref", type=int, default=1, choices=[0, 1])
    parser.add_argument("--train_rounds", type=int, default=1)
    parser.add_argument("--valid_rounds", type=int, default=1)
    parser.add_argument("--train_pool_count", type=int, default=1)
    parser.add_argument("--train_pool_seed_stride", type=int, default=1000)
    parser.add_argument(
        "--data_build_backend",
        type=str,
        default="threading",
        choices=["threading", "loky"],
        help="backend for baseline data generation Parallel calls",
    )
    parser.add_argument(
        "--data_parallel_backend",
        type=str,
        dest="data_build_backend",
        choices=["threading", "loky"],
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--stage1_feat_backend",
        type=str,
        default="serial",
        choices=["serial", "threading", "loky"],
        help="backend for Stage1 feature extraction; default serial avoids loky BrokenProcessPool on some envs",
    )
    parser.add_argument(
        "--data_n_jobs",
        type=int,
        default=-1,
        help="n_jobs used in mix_data_gen/target_domain_data_gen (-1 for all cores)",
    )
    parser.add_argument(
        "--umap_seeded",
        type=int,
        default=1,
        choices=[0, 1],
        help="1: fixed random_state for reproducibility (forces UMAP n_jobs=1); 0: random_state=None for speed",
    )
    parser.add_argument("--umap_n_jobs", type=int, default=1, help="UMAP worker threads; use -1 for all cores")
    parser.add_argument(
        "--hdbscan_core_dist_n_jobs",
        type=int,
        default=1,
        help="HDBSCAN core distance worker threads; use -1 for all cores",
    )
    args = parser.parse_args()
    force_umap_seeded = bool(int(os.getenv("STAGE1_FORCE_UMAP_SEEDED", "1")))
    umap_seeded_effective = bool(int(args.umap_seeded)) or force_umap_seeded

    paths = resolve_paths()
    seed_everything(args.seed)
    if args.force:
        for f in paths.windows_dir.glob("*_inputs.npy"):
            f.unlink(missing_ok=True)
        for f in paths.windows_dir.glob("*_targets.npy"):
            f.unlink(missing_ok=True)
        for f in paths.priors_dir.glob("*_priors.npz"):
            f.unlink(missing_ok=True)

    windows = _generate_windows(
        args.seed,
        train_data_dir=args.train_data_dir,
        test_data_dir=args.test_data_dir,
        train_rounds=int(args.train_rounds),
        valid_rounds=int(args.valid_rounds),
        data_build_backend=str(args.data_build_backend),
        data_n_jobs=int(args.data_n_jobs),
    )
    stage1_feat_n_jobs = 1 if str(args.stage1_feat_backend) == "serial" else int(args.data_n_jobs)
    split_features = {}
    for split, (x, y) in windows.items():
        split_features[split] = _extract_stage1_features(
            x,
            y,
            n_jobs=int(stage1_feat_n_jobs),
            parallel_backend=str(args.stage1_feat_backend),
        )

    train_tags = _build_train_sampling_tags(
        x_train=split_features["train"]["feature"],
        majority=split_features["train"]["majority"],
        label_entropy=split_features["train"]["label_entropy"],
        domain_raw=split_features["train"]["domain"],
        rf_std=split_features["train"]["rf_std"],
        seed=args.seed,
    )
    train_majority_pre = split_features["train"]["majority"].copy()
    train_complexity_pre = train_tags["complexity_bin"].copy()
    train_domain_pre = train_tags["domain_bin"].copy()
    keep = train_tags["sampled_idx"]
    x_train, y_train = windows["train"]
    windows["train"] = (x_train[keep], y_train[keep])
    split_features["train"] = _extract_stage1_features(
        windows["train"][0],
        windows["train"][1],
        n_jobs=int(stage1_feat_n_jobs),
        parallel_backend=str(args.stage1_feat_backend),
    )

    split_bucket_tags = {}
    for split, feat in split_features.items():
        comp_score = _compute_complexity_score(feat["feature"], feat["label_entropy"], feat["rf_std"])
        comp_bin = _assign_bin_from_edges(comp_score, train_tags["complexity_edges"])
        rf_bin = _assign_bin_from_edges(feat["domain"][:, 0], train_tags["rf_edges"])
        doa_bin = _assign_bin_from_edges(feat["domain"][:, 1], train_tags["doa_edges"])
        pri_bin = _assign_bin_from_edges(feat["domain"][:, 2], train_tags["pri_edges"])
        split_bucket_tags[split] = {
            "complexity_score": comp_score.astype(np.float32),
            "complexity_bin": comp_bin.astype(np.int64),
            "rf_bin": rf_bin.astype(np.int64),
            "doa_bin": doa_bin.astype(np.int64),
            "pri_bin": pri_bin.astype(np.int64),
            "domain_bin": (rf_bin * 100 + doa_bin * 10 + pri_bin).astype(np.int64),
        }

    robust_fit_splits = ["train"]
    if bool(int(args.use_valid_for_robust_stats)):
        robust_fit_splits.append("valid")
    x_fit_robust = np.concatenate([split_features[s]["feature"] for s in robust_fit_splits], axis=0).astype(np.float32)
    robust_stats = _fit_robust_stats(x_fit_robust)
    scaled = {k: _apply_robust_stats(v["feature"], robust_stats) for k, v in split_features.items()}

    # Global Stage1 prior model (baseline path) with optional valid pooling.
    prior_fit_splits = ["train"]
    if bool(int(args.use_valid_for_prior_fit)):
        prior_fit_splits.append("valid")
    x_fit_global = np.concatenate([scaled[s] for s in prior_fit_splits], axis=0).astype(np.float32)
    y_fit_global = np.concatenate([split_features[s]["majority"] for s in prior_fit_splits], axis=0).astype(np.int64)

    prior_tune_splits = ["valid"]
    if bool(int(args.prior_tune_use_target)):
        prior_tune_splits.extend(["testing_loader_mini", "targetmini"])
    if bool(int(args.prior_tune_use_testing_loader)):
        prior_tune_splits.append("testing_loader")
    prior_tune_splits = [s for s in prior_tune_splits if s in scaled]

    umap_model, clusterer, class_prob, largest_cluster_ratio, prior_autotune_diag = _fit_prior_with_optional_autotune(
        scaled=scaled,
        split_features=split_features,
        prior_fit_splits=prior_fit_splits,
        tune_splits=prior_tune_splits,
        seed=args.seed,
        enable_autotune=bool(int(args.prior_autotune)),
        umap_seeded=bool(umap_seeded_effective),
        umap_n_jobs=int(args.umap_n_jobs),
        hdbscan_core_dist_n_jobs=int(args.hdbscan_core_dist_n_jobs),
    )
    priors = {k: _predict_priors(v, umap_model, clusterer, class_prob) for k, v in scaled.items()}

    prior_calib_splits = ["train", "valid"]
    if bool(int(args.prior_tune_use_target)):
        prior_calib_splits.extend(["testing_loader_mini", "targetmini"])
    if bool(int(args.prior_tune_use_testing_loader)):
        prior_calib_splits.append("testing_loader")
    prior_calib_splits = [s for s in prior_calib_splits if s in priors]
    prior_calib_diag = _fit_prior_calibration(
        priors=priors,
        split_features=split_features,
        calib_splits=prior_calib_splits,
        enable=bool(int(args.prior_calibrate)),
    )
    _apply_prior_calibration_inplace(priors, prior_calib_diag)

    # Optional minimal targeted enhancement: specialize only pri_bin=1 windows.
    pri1_enabled = bool(int(PRI_BIN1_SPECIALIZED_ENABLE))
    train_pri1_mask = split_bucket_tags["train"]["pri_bin"] == 1
    train_pri1_count = int(np.sum(train_pri1_mask))
    pri1_fit_splits = ["train"] + (["valid"] if bool(int(args.use_valid_for_prior_fit)) else [])
    pri1_fit_x = []
    pri1_fit_y = []
    pri1_fit_count = 0
    for s in pri1_fit_splits:
        s_mask = split_bucket_tags[s]["pri_bin"] == 1
        if np.any(s_mask):
            pri1_fit_x.append(scaled[s][s_mask])
            pri1_fit_y.append(split_features[s]["majority"][s_mask])
            pri1_fit_count += int(np.sum(s_mask))
    pri1_active = bool(pri1_enabled and pri1_fit_count >= int(PRI_BIN1_MIN_TRAIN_WINDOWS))
    pri1_applied_windows: Dict[str, int] = {k: 0 for k in priors.keys()}
    pri1_blend_summary: Dict[str, Dict[str, float]] = {
        k: {
            "mean_alpha": 0.0,
            "max_alpha": 0.0,
            "applied_ratio": 0.0,
            "quality_delta_mean": 0.0,
            "quality_delta_p95": 0.0,
            "spec_ok_ratio": 0.0,
            "better_disc_ratio": 0.0,
        }
        for k in priors.keys()
    }
    pri1_largest_cluster_ratio = float(largest_cluster_ratio)

    if pri1_active:
        x_fit_pri1 = np.concatenate(pri1_fit_x, axis=0).astype(np.float32)
        y_fit_pri1 = np.concatenate(pri1_fit_y, axis=0).astype(np.int64)
        umap_pri1, clusterer_pri1, class_prob_pri1, pri1_largest_cluster_ratio = _fit_prior_model(
            x_fit_pri1,
            y_fit_pri1,
            args.seed + 101,
            n_neighbors=int(PRI_BIN1_UMAP_N_NEIGHBORS),
            min_dist=float(PRI_BIN1_UMAP_MIN_DIST),
            min_cluster_size_floor=int(PRI_BIN1_MIN_CLUSTER_SIZE_FLOOR),
            min_cluster_size_scale=float(PRI_BIN1_MIN_CLUSTER_SIZE_SCALE),
            umap_seeded=bool(umap_seeded_effective),
            umap_n_jobs=int(args.umap_n_jobs),
            hdbscan_core_dist_n_jobs=int(args.hdbscan_core_dist_n_jobs),
        )
        for split in priors.keys():
            split_pri1_mask = split_bucket_tags[split]["pri_bin"] == 1
            if not np.any(split_pri1_mask):
                continue
            pri1_applied_windows[split] = int(np.sum(split_pri1_mask))
            pri1_spec = _predict_priors(
                scaled[split][split_pri1_mask],
                umap_pri1,
                clusterer_pri1,
                class_prob_pri1,
            )
            pri1_global = {
                "prior_vec": priors[split]["prior_vec"][split_pri1_mask].copy(),
                "prior_confidence": priors[split]["prior_confidence"][split_pri1_mask].copy(),
                "prior_entropy": priors[split]["prior_entropy"][split_pri1_mask].copy(),
                "prior_margin": priors[split]["prior_margin"][split_pri1_mask].copy(),
                "all_noise_flag": priors[split]["all_noise_flag"][split_pri1_mask].copy(),
                "fallback_flag": priors[split]["fallback_flag"][split_pri1_mask].copy(),
            }
            pri1_fused, pri1_diag = _blend_prior_pack(pri1_global, pri1_spec)
            for key in ["prior_vec", "prior_confidence", "prior_entropy", "prior_margin", "all_noise_flag", "fallback_flag"]:
                priors[split][key][split_pri1_mask] = pri1_fused[key]
            alpha = pri1_diag["alpha"]
            q_delta = pri1_diag["quality_delta"]
            pri1_blend_summary[split] = {
                "mean_alpha": float(np.mean(alpha)),
                "max_alpha": float(np.max(alpha)),
                "applied_ratio": float(np.mean(alpha > 1e-6)),
                "quality_delta_mean": float(np.mean(q_delta)),
                "quality_delta_p95": float(np.quantile(q_delta, 0.95)),
                "spec_ok_ratio": float(np.mean(pri1_diag["spec_ok"] > 0.5)),
                "better_disc_ratio": float(np.mean(pri1_diag["better_disc"] > 0.5)),
            }

    # Weak-zone directional enhancement: backfill weak priors only on pri_bin=1 high-complexity windows.
    weakzone_ref_splits = ["train"] + (["valid"] if bool(int(args.use_valid_for_prior_fit)) else [])
    if bool(int(args.use_target_for_weakzone_ref)):
        weakzone_ref_splits.extend(["testing_loader_mini", "targetmini"])
    if bool(int(args.prior_tune_use_testing_loader)):
        weakzone_ref_splits.append("testing_loader")
    weakzone_ref_splits = [s for s in weakzone_ref_splits if s in scaled]

    backfill_knn = {"active": False}
    weakzone_backfill_diag = {
        "enabled": bool(int(WEAKZONE_BACKFILL_ENABLE)),
        "config": {
            "pri_bin_target": int(WEAKZONE_PRI_BIN_TARGET),
            "complexity_bin_min": int(WEAKZONE_COMPLEXITY_BIN_MIN),
            "knn_k": int(WEAKZONE_BACKFILL_K),
            "alpha_max": float(WEAKZONE_BACKFILL_ALPHA_MAX),
            "quality_pivot": float(WEAKZONE_BACKFILL_QUALITY_PIVOT),
            "quality_denom": float(WEAKZONE_BACKFILL_QUALITY_DENOM),
            "trigger_entropy": float(WEAKZONE_BACKFILL_TRIGGER_ENTROPY),
            "trigger_conf": float(WEAKZONE_BACKFILL_TRIGGER_CONF),
            "trust_conf": float(WEAKZONE_BACKFILL_TRUST_CONF),
            "trust_margin": float(WEAKZONE_BACKFILL_TRUST_MARGIN),
            "use_target_for_ref": bool(int(args.use_target_for_weakzone_ref)),
        },
        "ref_splits": weakzone_ref_splits,
        "train_ref_size": 0,
        "by_split": {k: {"active": False} for k in priors.keys()},
    }
    if bool(int(WEAKZONE_BACKFILL_ENABLE)):
        z_splits = {k: umap_model.transform(v) for k, v in scaled.items()}
        ref_z = []
        ref_y = []
        for s in weakzone_ref_splits:
            s_weak_ref = (
                (split_bucket_tags[s]["pri_bin"] == int(WEAKZONE_PRI_BIN_TARGET))
                & (split_bucket_tags[s]["complexity_bin"] >= int(WEAKZONE_COMPLEXITY_BIN_MIN))
            )
            if int(np.sum(s_weak_ref)) > 0:
                ref_z.append(z_splits[s][s_weak_ref])
                ref_y.append(split_features[s]["majority"][s_weak_ref])
        if len(ref_z) == 0:
            for s in weakzone_ref_splits:
                ref_z.append(z_splits[s])
                ref_y.append(split_features[s]["majority"])
        z_ref_pool = np.concatenate(ref_z, axis=0).astype(np.float32)
        y_ref_pool = np.concatenate(ref_y, axis=0).astype(np.int64)
        if int(z_ref_pool.shape[0]) < int(WEAKZONE_BACKFILL_K):
            z_ref_pool = np.concatenate([z_splits[s] for s in weakzone_ref_splits], axis=0).astype(np.float32)
            y_ref_pool = np.concatenate([split_features[s]["majority"] for s in weakzone_ref_splits], axis=0).astype(np.int64)
        backfill_knn = _fit_backfill_knn(
            z_ref=z_ref_pool,
            y_ref=y_ref_pool,
            k=int(WEAKZONE_BACKFILL_K),
        )
        weakzone_backfill_diag["train_ref_size"] = int(backfill_knn.get("ref_n", 0))
        if backfill_knn.get("active", False):
            for split in priors.keys():
                weakzone_backfill_diag["by_split"][split] = _apply_weakzone_backfill(
                    split=split,
                    prior_pack=priors[split],
                    z_split=z_splits[split],
                    split_bucket=split_bucket_tags[split],
                    backfill_knn=backfill_knn,
                )

    train_pool_count = int(max(1, args.train_pool_count))
    train_pool_seed_stride = int(max(1, args.train_pool_seed_stride))
    train_pools_root = paths.windows_dir / "train_pools"
    train_pools_root.mkdir(parents=True, exist_ok=True)
    train_pools_diag = {
        "enabled": bool(train_pool_count > 1),
        "pool_count": train_pool_count,
        "seed_stride": train_pool_seed_stride,
        "pool_dir": str(train_pools_root),
        "pools": [],
    }

    def _save_train_pool(pool_id: int, x_pool: np.ndarray, y_pool: np.ndarray, prior_pool: Dict[str, np.ndarray], summary: Dict):
        pool_dir = train_pools_root / f"pool_{pool_id:02d}"
        pool_dir.mkdir(parents=True, exist_ok=True)
        np.save(pool_dir / "train_inputs.npy", x_pool.astype(np.float32), allow_pickle=False)
        np.save(pool_dir / "train_targets.npy", y_pool.astype(np.int64), allow_pickle=False)
        np.savez_compressed(pool_dir / "train_priors.npz", **prior_pool)
        train_pools_diag["pools"].append(
            {
                "pool_id": int(pool_id),
                "path": str(pool_dir),
                **summary,
            }
        )

    # pool_00 is the default train split currently used by stage2.
    _save_train_pool(
        pool_id=0,
        x_pool=windows["train"][0],
        y_pool=windows["train"][1],
        prior_pool=priors["train"],
        summary={
            "seed": int(args.seed),
            "n_windows": int(windows["train"][0].shape[0]),
            "prior_entropy_mean": float(np.mean(priors["train"]["prior_entropy"])),
            "prior_margin_mean": float(np.mean(priors["train"]["prior_margin"])),
            "prior_conf_mean": float(np.mean(priors["train"]["prior_confidence"])),
            "fallback_ratio": float(np.mean(priors["train"]["fallback_flag"])),
            "all_noise_ratio": float(np.mean(priors["train"]["all_noise_flag"])),
            "weakzone_backfill_active": bool(weakzone_backfill_diag["by_split"]["train"].get("active", False)),
        },
    )

    for pid in range(1, train_pool_count):
        pool_seed = int(args.seed + pid * train_pool_seed_stride)
        x_pool, y_pool = _generate_train_windows_only(
            seed=pool_seed,
            train_data_dir=args.train_data_dir,
            test_data_dir=args.test_data_dir,
            train_rounds=int(args.train_rounds),
            data_build_backend=str(args.data_build_backend),
            data_n_jobs=int(args.data_n_jobs),
        )
        feat_pool = _extract_stage1_features(
            x_pool,
            y_pool,
            n_jobs=int(stage1_feat_n_jobs),
            parallel_backend=str(args.stage1_feat_backend),
        )
        scaled_pool = _apply_robust_stats(feat_pool["feature"], robust_stats)

        comp_score = _compute_complexity_score(feat_pool["feature"], feat_pool["label_entropy"], feat_pool["rf_std"])
        comp_bin = _assign_bin_from_edges(comp_score, train_tags["complexity_edges"])
        rf_bin = _assign_bin_from_edges(feat_pool["domain"][:, 0], train_tags["rf_edges"])
        doa_bin = _assign_bin_from_edges(feat_pool["domain"][:, 1], train_tags["doa_edges"])
        pri_bin = _assign_bin_from_edges(feat_pool["domain"][:, 2], train_tags["pri_edges"])
        pool_bucket = {
            "complexity_score": comp_score.astype(np.float32),
            "complexity_bin": comp_bin.astype(np.int64),
            "rf_bin": rf_bin.astype(np.int64),
            "doa_bin": doa_bin.astype(np.int64),
            "pri_bin": pri_bin.astype(np.int64),
            "domain_bin": (rf_bin * 100 + doa_bin * 10 + pri_bin).astype(np.int64),
        }

        prior_pool = _predict_priors(scaled_pool, umap_model, clusterer, class_prob)
        if bool(prior_calib_diag.get("active", False)):
            q = _apply_prior_transform(
                prior_pool["prior_vec"],
                temp=float(prior_calib_diag.get("selected_temp", 1.0)),
                class_weight=np.asarray(prior_calib_diag.get("class_weight", [1.0] * NUM_CLASSES), dtype=np.float32),
                class_power=float(prior_calib_diag.get("selected_class_power", 0.0)),
            )
            prior_pool["prior_vec"] = q.astype(np.float32)
            _refresh_prior_metrics(prior_pool)

        pri1_applied = 0
        if pri1_active:
            split_pri1_mask = pool_bucket["pri_bin"] == 1
            pri1_applied = int(np.sum(split_pri1_mask))
            if pri1_applied > 0:
                pri1_spec = _predict_priors(
                    scaled_pool[split_pri1_mask],
                    umap_pri1,
                    clusterer_pri1,
                    class_prob_pri1,
                )
                pri1_global = {
                    "prior_vec": prior_pool["prior_vec"][split_pri1_mask].copy(),
                    "prior_confidence": prior_pool["prior_confidence"][split_pri1_mask].copy(),
                    "prior_entropy": prior_pool["prior_entropy"][split_pri1_mask].copy(),
                    "prior_margin": prior_pool["prior_margin"][split_pri1_mask].copy(),
                    "all_noise_flag": prior_pool["all_noise_flag"][split_pri1_mask].copy(),
                    "fallback_flag": prior_pool["fallback_flag"][split_pri1_mask].copy(),
                }
                pri1_fused, _ = _blend_prior_pack(pri1_global, pri1_spec)
                for key in ["prior_vec", "prior_confidence", "prior_entropy", "prior_margin", "all_noise_flag", "fallback_flag"]:
                    prior_pool[key][split_pri1_mask] = pri1_fused[key]

        weak_diag = {"active": False}
        if bool(int(WEAKZONE_BACKFILL_ENABLE)) and bool(backfill_knn.get("active", False)):
            z_pool = umap_model.transform(scaled_pool)
            weak_diag = _apply_weakzone_backfill(
                split=f"train_pool_{pid:02d}",
                prior_pack=prior_pool,
                z_split=z_pool,
                split_bucket=pool_bucket,
                backfill_knn=backfill_knn,
            )

        n_pool = int(prior_pool["prior_vec"].shape[0])
        prior_pool["largest_cluster_ratio"] = np.full((n_pool,), largest_cluster_ratio, dtype=np.float32)
        _save_train_pool(
            pool_id=pid,
            x_pool=x_pool,
            y_pool=y_pool,
            prior_pool=prior_pool,
            summary={
                "seed": int(pool_seed),
                "n_windows": int(x_pool.shape[0]),
                "prior_entropy_mean": float(np.mean(prior_pool["prior_entropy"])),
                "prior_margin_mean": float(np.mean(prior_pool["prior_margin"])),
                "prior_conf_mean": float(np.mean(prior_pool["prior_confidence"])),
                "fallback_ratio": float(np.mean(prior_pool["fallback_flag"])),
                "all_noise_ratio": float(np.mean(prior_pool["all_noise_flag"])),
                "pri_bin1_applied_windows": int(pri1_applied),
                "weakzone_backfill_active": bool(weak_diag.get("active", False)),
            },
        )

    dump_json(train_pools_diag, train_pools_root / "manifest.json")

    for split in priors:
        n_split = int(priors[split]["prior_vec"].shape[0])
        priors[split]["largest_cluster_ratio"] = np.full((n_split,), largest_cluster_ratio, dtype=np.float32)

    for split, (x, y) in windows.items():
        np.save(paths.windows_dir / f"{split}_inputs.npy", x.astype(np.float32), allow_pickle=False)
        np.save(paths.windows_dir / f"{split}_targets.npy", y.astype(np.int64), allow_pickle=False)
        np.savez_compressed(paths.priors_dir / f"{split}_priors.npz", **priors[split])

    np.savez_compressed(paths.windows_dir / "train_sampling_tags.npz", **train_tags)

    split_meta = {k: _split_summary(k, windows[k][0], windows[k][1]) for k in windows.keys()}
    dump_json(split_meta, paths.windows_dir / "split_meta.json")

    audit = {
        "generated_at": datetime.datetime.now().strftime("%F %T"),
        "protocol": "baseline-source-aligned",
        "stage1_prior_fit_pool": {
            "use_valid_for_prior_fit": bool(int(args.use_valid_for_prior_fit)),
            "fit_splits": prior_fit_splits,
            "fit_windows": int(x_fit_global.shape[0]),
        },
        "stage1_robust_fit_pool": {
            "use_valid_for_robust_stats": bool(int(args.use_valid_for_robust_stats)),
            "fit_splits": robust_fit_splits,
            "fit_windows": int(x_fit_robust.shape[0]),
        },
        "stage1_data_rebuild": {
            "train_rounds": int(args.train_rounds),
            "valid_rounds": int(args.valid_rounds),
            "use_target_for_weakzone_ref": bool(int(args.use_target_for_weakzone_ref)),
            "data_parallel_backend": str(args.data_build_backend),
            "data_build_backend": str(args.data_build_backend),
            "stage1_feat_backend": str(args.stage1_feat_backend),
            "data_n_jobs": int(args.data_n_jobs),
        },
        "stage1_runtime": {
            "umap_seeded": bool(umap_seeded_effective),
            "umap_seeded_forced": bool(force_umap_seeded),
            "umap_n_jobs": int(args.umap_n_jobs),
            "hdbscan_core_dist_n_jobs": int(args.hdbscan_core_dist_n_jobs),
        },
        "stage1_train_pools": train_pools_diag,
        "stage1_prior_autotune": prior_autotune_diag,
        "stage1_prior_calibration": prior_calib_diag,
        "split_distribution": split_meta,
        "train_sampling_protocol": {
            "candidate_factor": float(TRAIN_CANDIDATE_FACTOR),
            "class_floor_ratio": float(TRAIN_CLASS_FLOOR_RATIO),
            "complexity_bins": int(COMPLEXITY_BINS),
            "domain_bins_rf": int(DOMAIN_BINS_RF),
            "domain_bins_doa": int(DOMAIN_BINS_DOA),
            "domain_bins_pri": int(DOMAIN_BINS_PRI),
            "sampling_mode": "without_replacement_first",
            "sampled_size": int(train_tags["sampled_idx"].shape[0]),
            "sampled_target_n": int(train_tags["sampled_target_n"][0]),
            "sampled_unique_n": int(train_tags["sampled_unique_n"][0]),
            "sampled_unique_ratio": float(train_tags["sampled_unique_ratio"][0]),
            "sampled_duplicate_ratio": float(train_tags["sampled_duplicate_ratio"][0]),
            "sampling_with_replacement": bool(int(train_tags["sampling_with_replacement"][0])),
            "sampled_class_count": {
                str(i): int(v)
                for i, v in enumerate(
                    np.bincount(
                        train_majority_pre[train_tags["sampled_idx"]],
                        minlength=NUM_CLASSES,
                    ).tolist()
                )
            },
            "sampled_complexity_count": {
                str(i): int(v)
                for i, v in enumerate(
                    np.bincount(
                        train_complexity_pre[train_tags["sampled_idx"]],
                        minlength=max(1, int(train_complexity_pre.max()) + 1),
                    ).tolist()
                )
            },
            "domain_bucket_coverage": {
                "original_unique_buckets": int(np.unique(train_domain_pre).shape[0]),
                "sampled_unique_buckets": int(np.unique(train_domain_pre[train_tags["sampled_idx"]]).shape[0]),
                "coverage_ratio": float(
                    np.unique(train_domain_pre[train_tags["sampled_idx"]]).shape[0]
                    / max(1, np.unique(train_domain_pre).shape[0])
                ),
            },
        },
        "domain_stats": {
            k: {
                "rf": summarize_numeric(v["domain"][:, 0]),
                "doa": summarize_numeric(v["domain"][:, 1]),
                "pri": summarize_numeric(v["domain"][:, 2]),
            }
            for k, v in split_features.items()
        },
        "stage1_prior_quality": {
            k: {
                "prior_entropy": summarize_numeric(v["prior_entropy"]),
                "prior_margin": summarize_numeric(v["prior_margin"]),
                "prior_confidence": summarize_numeric(v["prior_confidence"]),
                "all_noise_ratio": float(np.mean(v["all_noise_flag"])),
                "fallback_ratio": float(np.mean(v["fallback_flag"])),
                "largest_cluster_ratio": float(np.mean(v["largest_cluster_ratio"])),
            }
            for k, v in priors.items()
        },
        "stage1_mode_collapse": {
            k: _prior_mode_stats(v["prior_vec"], decimals=6, topk=10) for k, v in priors.items()
        },
        "stage1_bucket_diagnosis": {
            k: {
                "complexity_score": summarize_numeric(split_bucket_tags[k]["complexity_score"]),
                "complexity_bin_stats": _complexity_bucket_stats(split_bucket_tags[k]["complexity_bin"], priors[k]),
                "complexity_pri_joint_stats": _complexity_pri_joint_stats(
                    split_bucket_tags[k]["complexity_bin"],
                    split_bucket_tags[k]["pri_bin"],
                    priors[k],
                ),
            }
            for k in priors.keys()
        },
        "stage1_pri_bin1_specialized": {
            "enabled": pri1_enabled,
            "active": pri1_active,
            "strategy": "soft_blend_on_quality_gain",
            "min_train_windows": int(PRI_BIN1_MIN_TRAIN_WINDOWS),
            "train_pri_bin1_windows": train_pri1_count,
            "fit_pri_bin1_windows": int(pri1_fit_count),
            "fit_splits": pri1_fit_splits,
            "train_pri_bin1_ratio": float(train_pri1_count / max(1, int(split_bucket_tags["train"]["pri_bin"].shape[0]))),
            "specialized_params": {
                "umap_n_neighbors": int(PRI_BIN1_UMAP_N_NEIGHBORS),
                "umap_min_dist": float(PRI_BIN1_UMAP_MIN_DIST),
                "min_cluster_size_floor": int(PRI_BIN1_MIN_CLUSTER_SIZE_FLOOR),
                "min_cluster_size_scale": float(PRI_BIN1_MIN_CLUSTER_SIZE_SCALE),
                "blend_max_alpha": float(PRI_BIN1_BLEND_MAX_ALPHA),
                "blend_min_quality_delta": float(PRI_BIN1_BLEND_MIN_QUALITY_DELTA),
                "blend_quality_denom": float(PRI_BIN1_BLEND_QUALITY_DENOM),
            },
            "largest_cluster_ratio": {
                "global": float(largest_cluster_ratio),
                "pri_bin1": float(pri1_largest_cluster_ratio),
            },
            "applied_windows_by_split": {
                split: {
                    "count": int(cnt),
                    "ratio": float(cnt / max(1, int(priors[split]["prior_vec"].shape[0]))),
                }
                for split, cnt in pri1_applied_windows.items()
            },
            "blend_summary_by_split": pri1_blend_summary,
            "pri_bin1_effect_by_split": {
                split: _prior_subset_summary(priors[split], split_bucket_tags[split]["pri_bin"] == 1)
                for split in priors.keys()
            },
        },
        "stage1_weakzone_backfill": weakzone_backfill_diag,
        "numeric_stability": {
            k: {
                "pri_le_zero_ratio": float(np.mean(v["diag"][:, 0])),
                "ratio_raw_extreme_ratio": float(np.mean(v["diag"][:, 1])),
                "ratio_log_clip_ratio": float(np.mean(v["diag"][:, 2])),
            }
            for k, v in split_features.items()
        },
        "duplicate_check": {k: _duplicates_report(windows[k][0]) for k in windows.keys()},
    }
    quality_gate = _build_stage1_quality_gate(audit)
    audit["stage1_quality_gate"] = quality_gate
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    audit_path = paths.logs_dir / f"data_audit_{ts}.json"
    dump_json(audit, audit_path)
    dump_json(audit, paths.logs_dir / "data_audit_latest.json")

    meta = {
        "windows_dir": str(paths.windows_dir),
        "priors_dir": str(paths.priors_dir),
        "audit_json": str(audit_path),
        "split_meta": str(paths.windows_dir / "split_meta.json"),
        "train_sampling_tags": str(paths.windows_dir / "train_sampling_tags.npz"),
        "stage1_prior_fit_pool": {
            "use_valid_for_prior_fit": bool(int(args.use_valid_for_prior_fit)),
            "fit_splits": prior_fit_splits,
            "fit_windows": int(x_fit_global.shape[0]),
        },
        "stage1_robust_fit_pool": {
            "use_valid_for_robust_stats": bool(int(args.use_valid_for_robust_stats)),
            "fit_splits": robust_fit_splits,
            "fit_windows": int(x_fit_robust.shape[0]),
        },
        "stage1_data_rebuild": {
            "train_rounds": int(args.train_rounds),
            "valid_rounds": int(args.valid_rounds),
            "use_target_for_weakzone_ref": bool(int(args.use_target_for_weakzone_ref)),
            "weakzone_ref_splits": weakzone_ref_splits,
            "data_parallel_backend": str(args.data_build_backend),
            "data_build_backend": str(args.data_build_backend),
            "stage1_feat_backend": str(args.stage1_feat_backend),
            "data_n_jobs": int(args.data_n_jobs),
        },
        "stage1_runtime": {
            "umap_seeded": bool(umap_seeded_effective),
            "umap_seeded_forced": bool(force_umap_seeded),
            "umap_n_jobs": int(args.umap_n_jobs),
            "hdbscan_core_dist_n_jobs": int(args.hdbscan_core_dist_n_jobs),
        },
        "stage1_train_pools": train_pools_diag,
        "stage1_prior_autotune": prior_autotune_diag,
        "stage1_prior_calibration": prior_calib_diag,
        "stage1_quality_gate": {
            "enabled": bool(int(args.strict_quality_gate)),
            "pass": bool(quality_gate["pass"]),
            "failed_checks": quality_gate["failed_checks"],
            "warnings": quality_gate.get("warnings", []),
        },
        "robust_feature": {
            "pri_eps": float(PRI_EPS),
            "pri_fallback": float(PRI_FALLBACK),
            "ratio_raw_extreme": float(RATIO_RAW_EXTREME),
            "ratio_log_hard_clip": float(RATIO_LOG_HARD_CLIP),
            "clip_low_q": float(ROBUST_CLIP_LOW_Q),
            "clip_high_q": float(ROBUST_CLIP_HIGH_Q),
        },
    }
    dump_json(meta, paths.priors_dir / "meta.json")
    dump_json(meta, paths.priors_dir / "prior_cache_meta.json")
    print("build_priors done")
    print("audit:", audit_path)
    print(
        "stage1_quality_gate:",
        quality_gate["pass"],
        "failed:",
        quality_gate["failed_checks"],
        "warnings:",
        quality_gate.get("warnings", []),
    )

    if bool(int(args.strict_quality_gate)) and quality_gate["enabled"] and (not quality_gate["pass"]):
        raise RuntimeError(f"Stage1 quality gate failed: {quality_gate['failed_checks']}")


if __name__ == "__main__":
    main()
