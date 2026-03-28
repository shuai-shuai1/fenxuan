import numpy as np


EPS = 1e-8


def _as_float_window(window: np.ndarray) -> np.ndarray:
    w = np.asarray(window, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] != 5:
        raise ValueError(f"window must have shape [L, 5], got {w.shape}")
    return w


def robust_scale(x: np.ndarray, eps: float = EPS) -> np.ndarray:
    """
    Robust scale per feature with median / IQR.

    Args:
        x: [L, F]
    Returns:
        [L, F]
    """
    median = np.median(x, axis=0, keepdims=True)
    q1 = np.percentile(x, 25, axis=0, keepdims=True)
    q3 = np.percentile(x, 75, axis=0, keepdims=True)
    iqr = np.maximum(q3 - q1, eps)
    return (x - median) / iqr


def pri_from_toa(toa: np.ndarray, eps: float = EPS) -> np.ndarray:
    """
    Build PRI from TOA using first-order difference.

    Args:
        toa: [L]
    Returns:
        pri: [L], strictly positive
    """
    diff = np.diff(toa, prepend=toa[0])
    # The first token has no previous pulse; use median positive delta as stable fallback.
    positive = diff[diff > 0]
    fallback = np.median(positive) if positive.size > 0 else 1.0
    diff[0] = fallback
    return np.maximum(diff, eps).astype(np.float32)


def build_window_features(window: np.ndarray, eps: float = EPS) -> np.ndarray:
    """
    Build clustering features from baseline window tensor.

    Input convention follows baseline [L, 5]:
        [TOA, RF, PW, PA, DOA]

    Returned features use only current-data measurable quantities and stable derivations:
        [TOA, RF, PW, PA, DOA, PRI, PW/PRI, sin(DOA), cos(DOA), log1p(RF), log1p(PRI)]

    Args:
        window: [L, 5]
    Returns:
        features: [L, 11], robust scaled.
    """
    w = _as_float_window(window)
    toa = w[:, 0]
    rf = w[:, 1]
    pw = w[:, 2]
    pa = w[:, 3]
    doa = w[:, 4]

    pri = pri_from_toa(toa, eps=eps)
    pw_over_pri = pw / (pri + eps)
    doa_rad = np.deg2rad(doa)
    doa_sin = np.sin(doa_rad)
    doa_cos = np.cos(doa_rad)
    log_rf = np.log1p(np.maximum(rf, 0.0))
    log_pri = np.log1p(pri)

    feats = np.stack(
        [
            toa,
            rf,
            pw,
            pa,
            doa,
            pri,
            pw_over_pri,
            doa_sin,
            doa_cos,
            log_rf,
            log_pri,
        ],
        axis=1,
    ).astype(np.float32)

    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return robust_scale(feats, eps=eps).astype(np.float32)

