from typing import Tuple

import numpy as np
from sklearn.metrics import f1_score


def complexity_score_from_q(q: np.ndarray) -> np.ndarray:
    """
    Fixed complexity formula (window-level), q shape [N, 8]:
      0 all_noise_flag
      1 fallback_umap_flag
      2 fallback_hdb_flag
      3 n_clusters_norm
      4 largest_cluster_ratio
      5 prior_entropy
      6 prior_margin
      7 boundary_ratio
    """
    arr = np.asarray(q, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 8:
        raise ValueError(f"q must be [N,8], got {arr.shape}")
    all_noise = arr[:, 0]
    fb_umap = arr[:, 1]
    fb_hdb = arr[:, 2]
    largest_cluster_ratio = arr[:, 4]
    prior_entropy = arr[:, 5]
    prior_margin = arr[:, 6]
    boundary_ratio = arr[:, 7]
    score = (
        0.35 * (1.0 - largest_cluster_ratio)
        + 0.25 * prior_entropy
        + 0.20 * (1.0 - prior_margin)
        + 0.10 * boundary_ratio
        + 0.05 * all_noise
        + 0.025 * fb_umap
        + 0.025 * fb_hdb
    )
    return np.asarray(score, dtype=np.float32)


def hard_window_mask_from_q(q: np.ndarray, hard_ratio: float = 0.55) -> Tuple[np.ndarray, float]:
    """
    Fixed hard-window definition:
      hard windows = top 55% complexity -> threshold at q45.
    Returns:
      mask [N] bool
      threshold float
    """
    if hard_ratio <= 0.0 or hard_ratio >= 1.0:
        raise ValueError(f"hard_ratio must be in (0,1), got {hard_ratio}")
    score = complexity_score_from_q(q)
    q45 = float(np.quantile(score, 1.0 - float(hard_ratio)))
    mask = score >= q45
    return mask, q45


def present_class_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 12) -> float:
    t = np.asarray(y_true).reshape(-1).astype(np.int64)
    p = np.asarray(y_pred).reshape(-1).astype(np.int64)
    if t.size <= 0:
        return 0.0
    labels = np.unique(t)
    labels = labels[(labels >= 0) & (labels < int(num_classes))]
    if labels.size <= 0:
        labels = np.arange(int(num_classes), dtype=np.int64)
    return float(f1_score(t, p, labels=labels, average="macro", zero_division=0))


def f1_proxy_hard_windows(
    y_true_windows: np.ndarray,
    y_pred_windows: np.ndarray,
    q_windows: np.ndarray,
    num_classes: int = 12,
    hard_ratio: float = 0.55,
) -> float:
    """
    Fixed v1 definition:
      - hard windows: complexity >= q45 (top 55%)
      - metric: token-level present-class macro-F1 on hard windows
    """
    yt = np.asarray(y_true_windows)
    yp = np.asarray(y_pred_windows)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true/y_pred shape mismatch: {yt.shape} vs {yp.shape}")
    if yt.ndim != 2:
        raise ValueError(f"window labels must be [N,L], got {yt.shape}")
    if yt.shape[0] != np.asarray(q_windows).shape[0]:
        raise ValueError(
            f"window count mismatch between labels and q: {yt.shape[0]} vs {np.asarray(q_windows).shape[0]}"
        )
    hard_mask, _ = hard_window_mask_from_q(q_windows, hard_ratio=hard_ratio)
    if not np.any(hard_mask):
        return 0.0
    return present_class_macro_f1(
        y_true=yt[hard_mask].reshape(-1),
        y_pred=yp[hard_mask].reshape(-1),
        num_classes=num_classes,
    )
