from typing import Dict, Tuple

import numpy as np

EPS = 1e-8


def _softmax_neg_dist(dist: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), EPS)
    z = -dist / t
    z = z - np.max(z, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.maximum(np.sum(ez, axis=-1, keepdims=True), EPS)


def fit_class_centroids(
    umap_tokens: np.ndarray,
    labels: np.ndarray,
    num_classes: int = 12,
    tau_scale: float = 1.2,
    tau_percentile: float = 95.0,
) -> Dict[str, np.ndarray]:
    """
    Phase-C fixed prototype setup:
      - class centroid in UMAP space
      - tau_c = 1.2 * P95(dist_to_mu_c)
    """
    x = np.asarray(umap_tokens, dtype=np.float32)
    y = np.asarray(labels).reshape(-1).astype(np.int64)
    if x.ndim != 2:
        raise ValueError(f"umap_tokens must be [N,D], got {x.shape}")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError(f"labels shape mismatch: x={x.shape}, y={y.shape}")

    c = int(num_classes)
    d = int(x.shape[1])
    mu = np.zeros((c, d), dtype=np.float32)
    tau = np.ones((c,), dtype=np.float32)
    valid = np.zeros((c,), dtype=np.float32)

    for cls in range(c):
        mask = y == cls
        if not np.any(mask):
            continue
        cls_x = x[mask]
        cls_mu = np.mean(cls_x, axis=0)
        dist = np.linalg.norm(cls_x - cls_mu[None, :], axis=-1)
        p95 = float(np.percentile(dist, float(tau_percentile))) if dist.size > 0 else 1.0
        mu[cls] = cls_mu.astype(np.float32)
        tau[cls] = float(max(EPS, float(tau_scale) * p95))
        valid[cls] = 1.0

    return {"mu": mu, "tau": tau, "valid": valid}


def token_posterior_by_nearest_centroid(
    umap_tokens: np.ndarray,
    centroid_pack: Dict[str, np.ndarray],
    window_prior_cls: np.ndarray,
    temperature: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Phase-C fixed matching:
      - nearest centroid in UMAP space
      - if min_dist > tau_c -> low-confidence fallback prior:
          0.8*uniform + 0.2*window_prior_cls
          noise_flag=1, confidence=0.05, margin=0

    Returns:
      token_prior_cls [T,C]
      token_aux [T,3] = (confidence, margin, noise_flag)
    """
    x = np.asarray(umap_tokens, dtype=np.float32)
    mu = np.asarray(centroid_pack["mu"], dtype=np.float32)
    tau = np.asarray(centroid_pack["tau"], dtype=np.float32)
    valid = np.asarray(centroid_pack.get("valid", np.ones_like(tau)), dtype=np.float32)
    wp = np.asarray(window_prior_cls, dtype=np.float32).reshape(-1)

    if x.ndim != 2:
        raise ValueError(f"umap_tokens must be [T,D], got {x.shape}")
    if mu.ndim != 2 or mu.shape[1] != x.shape[1]:
        raise ValueError(f"centroid mu shape mismatch: x={x.shape}, mu={mu.shape}")
    if tau.ndim != 1 or tau.shape[0] != mu.shape[0]:
        raise ValueError(f"tau shape mismatch: tau={tau.shape}, classes={mu.shape[0]}")
    if wp.ndim != 1 or wp.shape[0] != mu.shape[0]:
        raise ValueError(f"window_prior_cls must be [C], got {wp.shape} with C={mu.shape[0]}")

    t = int(x.shape[0])
    c = int(mu.shape[0])
    dist = np.linalg.norm(x[:, None, :] - mu[None, :, :], axis=-1)
    invalid_mask = valid < 0.5
    if np.any(invalid_mask):
        dist[:, invalid_mask] = 1e6

    nearest = np.argmin(dist, axis=-1)
    nearest_dist = dist[np.arange(t), nearest]
    nearest_tau = tau[nearest]
    accept = nearest_dist <= nearest_tau

    posterior = _softmax_neg_dist(dist, temperature=float(temperature)).astype(np.float32)
    uniform = np.full((c,), fill_value=1.0 / max(1, c), dtype=np.float32)
    low_conf = (0.8 * uniform + 0.2 * wp).astype(np.float32)
    low_conf = low_conf / np.maximum(np.sum(low_conf), EPS)
    posterior[~accept] = low_conf[None, :]

    top2 = np.partition(posterior, kth=max(0, c - 2), axis=-1)[:, -2:]
    top1 = np.max(posterior, axis=-1)
    top2_sorted = np.sort(top2, axis=-1)
    margin = (top2_sorted[:, -1] - top2_sorted[:, -2]).astype(np.float32)

    confidence = top1.astype(np.float32)
    noise_flag = (~accept).astype(np.float32)
    confidence[~accept] = 0.05
    margin[~accept] = 0.0

    token_aux = np.stack([confidence, margin, noise_flag], axis=-1).astype(np.float32)
    return posterior.astype(np.float32), token_aux
