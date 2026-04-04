from dataclasses import dataclass, asdict
from typing import Dict, Tuple
import warnings

import numpy as np
from sklearn.neighbors import NearestNeighbors

from presort_ebdsc.feature_builder_ebdsc import build_window_features

try:
    import umap
except Exception:  # pragma: no cover
    umap = None

try:
    import hdbscan
except Exception:  # pragma: no cover
    hdbscan = None


EPS = 1e-8


# Keep deterministic behavior (random_state fixed) while silencing UMAP's
# repetitive n_jobs warning that clutters terminals in multi-process runs.
warnings.filterwarnings(
    "ignore",
    message=r"n_jobs value .* overridden to 1 by setting random_state\. Use no seed for parallelism\.",
    category=UserWarning,
    module=r"umap\.umap_",
)


@dataclass
class PriorExtractionReport:
    umap_fallback: bool = False
    hdbscan_fallback: bool = False
    density_fallback: bool = False
    all_noise_window: bool = False
    n_clusters: int = 0
    n_clusters_norm: float = 0.0
    largest_cluster_ratio: float = 0.0
    prior_entropy: float = 0.0
    prior_margin: float = 0.0
    boundary_ratio: float = 0.0
    p_conf_mean: float = 0.0
    p_anom_mean: float = 0.0
    reason: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _minmax01(x: np.ndarray, eps: float = EPS) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x_min = np.min(x)
    x_max = np.max(x)
    if (x_max - x_min) <= eps:
        return np.full_like(x, 0.5, dtype=np.float32)
    return ((x - x_min) / (x_max - x_min + eps)).astype(np.float32)


class UmapHdbscanPriorExtractor:
    """
    Per-window prior extractor:
      feature_builder -> UMAP -> HDBSCAN -> priors[L, 4]

    Priors:
      p_conf    in [0,1]
      p_anom    in [0,1]
      p_mass    in [0,1]
      p_density in [0,1]
    """

    def __init__(
        self,
        umap_n_neighbors: int = 30,
        umap_min_dist: float = 0.1,
        umap_n_components: int = 2,
        hdbscan_min_cluster_size: int = 30,
        hdbscan_min_samples: int = 10,
        conf_cluster_ref_size: int = 64,
        density_k: int = 10,
        random_state: int = 3407,
        num_known_classes: int = 12,
    ):
        self.umap_n_neighbors = int(max(2, umap_n_neighbors))
        self.umap_min_dist = float(max(0.0, umap_min_dist))
        self.umap_n_components = int(max(2, umap_n_components))
        self.hdbscan_min_cluster_size = int(max(2, hdbscan_min_cluster_size))
        self.hdbscan_min_samples = int(max(1, hdbscan_min_samples))
        self.conf_cluster_ref_size = int(max(1, conf_cluster_ref_size))
        self.density_k = int(max(1, density_k))
        self.random_state = int(random_state)
        self.num_known_classes = int(max(1, num_known_classes))

    def _run_umap(self, x: np.ndarray) -> Tuple[np.ndarray, bool, str]:
        if umap is None:
            return x.astype(np.float32), True, "umap_not_installed"

        try:
            n = x.shape[0]
            n_neighbors = min(self.umap_n_neighbors, max(2, n - 1))
            n_components = min(self.umap_n_components, x.shape[1])
            reducer = umap.UMAP(
                n_neighbors=n_neighbors,
                min_dist=self.umap_min_dist,
                n_components=n_components,
                metric="euclidean",
                random_state=self.random_state,
            )
            emb = reducer.fit_transform(x).astype(np.float32)
            emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)
            return emb, False, ""
        except Exception as exc:  # pragma: no cover
            return x.astype(np.float32), True, f"umap_failed:{exc}"

    def _run_hdbscan(self, emb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, str]:
        n = emb.shape[0]
        labels = np.full(n, -1, dtype=np.int32)
        membership = np.zeros(n, dtype=np.float32)
        outlier = np.ones(n, dtype=np.float32)

        if hdbscan is None:
            return labels, membership, outlier, True, "hdbscan_not_installed"

        try:
            mcs = min(self.hdbscan_min_cluster_size, max(2, n))
            ms = min(self.hdbscan_min_samples, mcs)
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=mcs,
                min_samples=ms,
            )
            labels = clusterer.fit_predict(emb).astype(np.int32)
            if hasattr(clusterer, "probabilities_"):
                membership = np.asarray(clusterer.probabilities_, dtype=np.float32)
            if hasattr(clusterer, "outlier_scores_"):
                outlier = np.asarray(clusterer.outlier_scores_, dtype=np.float32)

            membership = np.nan_to_num(membership, nan=0.0, posinf=0.0, neginf=0.0)
            outlier = np.nan_to_num(outlier, nan=1.0, posinf=1.0, neginf=0.0)
            membership = np.clip(membership, 0.0, 1.0)
            outlier = np.clip(outlier, 0.0, None)
            return labels, membership, outlier, False, ""
        except Exception as exc:  # pragma: no cover
            return labels, membership, outlier, True, f"hdbscan_failed:{exc}"

    def _density_prior(self, emb: np.ndarray) -> Tuple[np.ndarray, bool]:
        n = emb.shape[0]
        if n <= 2:
            return np.full(n, 0.5, dtype=np.float32), True

        try:
            k_eff = min(self.density_k + 1, n)
            nbrs = NearestNeighbors(n_neighbors=k_eff)
            nbrs.fit(emb)
            dist, _ = nbrs.kneighbors(emb)
            if k_eff > 1:
                mean_dist = dist[:, 1:].mean(axis=1)
            else:
                mean_dist = dist[:, 0]
            rho = 1.0 / (mean_dist + EPS)
            p_density = _minmax01(rho)
            return p_density.astype(np.float32), False
        except Exception:  # pragma: no cover
            return np.full(n, 0.5, dtype=np.float32), True

    def _build_priors(
        self,
        labels: np.ndarray,
        membership: np.ndarray,
        outlier: np.ndarray,
        p_density: np.ndarray,
    ) -> np.ndarray:
        n = labels.shape[0]

        p_conf = np.zeros(n, dtype=np.float32)
        p_mass = np.zeros(n, dtype=np.float32)

        uniq = [int(v) for v in np.unique(labels) if int(v) >= 0]
        for c in uniq:
            idx = labels == c
            sz = int(np.sum(idx))
            scale = np.clip(sz / float(self.conf_cluster_ref_size), 0.0, 1.0)
            p_conf[idx] = membership[idx] * scale
            p_mass[idx] = sz / float(n)

        finite_outlier = outlier[np.isfinite(outlier)]
        q95 = np.percentile(finite_outlier, 95) if finite_outlier.size > 0 else 1.0
        denom = max(float(q95), EPS)
        o_norm = np.clip(outlier / denom, 0.0, 1.0)

        p_anom = np.clip(0.5 * (1.0 - membership) + 0.5 * o_norm, 0.0, 1.0).astype(np.float32)
        noise_idx = labels == -1
        if np.any(noise_idx):
            p_anom[noise_idx] = np.maximum(p_anom[noise_idx], 0.9)

        if np.all(noise_idx):
            p_conf[:] = 0.0
            p_mass[:] = 0.0
            p_anom[:] = np.maximum(p_anom, 0.9)

        priors = np.stack([p_conf, p_anom, p_mass, p_density], axis=1).astype(np.float32)
        priors = np.nan_to_num(priors, nan=0.0, posinf=1.0, neginf=0.0)
        priors = np.clip(priors, 0.0, 1.0)
        return priors

    @staticmethod
    def _cluster_share_stats(labels: np.ndarray) -> Tuple[int, float, float, float]:
        n = int(labels.shape[0])
        valid_labels = labels[labels >= 0]
        if valid_labels.size == 0 or n <= 0:
            return 0, 0.0, 0.0, 0.0

        uniq, counts = np.unique(valid_labels, return_counts=True)
        _ = uniq  # keep explicit for readability
        counts = counts.astype(np.float32)
        if counts.size <= 0:
            return 0, 0.0, 0.0, 0.0

        n_clusters = int(counts.size)
        shares_total = counts / float(max(1, n))  # hard-count share over full window
        shares_sorted = np.sort(shares_total)[::-1]
        top1 = float(shares_sorted[0]) if shares_sorted.size >= 1 else 0.0
        top2 = float(shares_sorted[1]) if shares_sorted.size >= 2 else 0.0
        margin = float(max(0.0, top1 - top2))

        # Entropy over valid-cluster share distribution.
        if n_clusters <= 1:
            entropy = 0.0
        else:
            probs = counts / float(np.sum(counts))
            probs = np.clip(probs, EPS, 1.0)
            entropy_raw = float(-np.sum(probs * np.log(probs)))
            entropy = float(entropy_raw / max(EPS, np.log(float(n_clusters))))
            entropy = float(np.clip(entropy, 0.0, 1.0))
        return n_clusters, top1, entropy, margin

    @staticmethod
    def _boundary_ratio(
        labels: np.ndarray,
        membership: np.ndarray,
        emb: np.ndarray,
        hdbscan_fallback: bool,
    ) -> float:
        # Prefer membership-strength boundary proxy when available.
        if (
            not hdbscan_fallback
            and membership.size == labels.size
            and np.any(np.isfinite(membership))
            and float(np.nanstd(membership)) > EPS
        ):
            low_conf = (labels == -1) | (membership < 0.5)
            return float(np.mean(low_conf.astype(np.float32)))

        # Fallback approximation: distance outliers in embedding space.
        if emb.ndim == 2 and emb.shape[0] > 2:
            center = np.median(emb, axis=0, keepdims=True)
            dist = np.linalg.norm(emb - center, axis=1)
            dist = np.nan_to_num(dist, nan=0.0, posinf=0.0, neginf=0.0)
            thr = float(np.percentile(dist, 90))
            return float(np.mean((dist >= thr).astype(np.float32)))

        return float(np.mean((labels == -1).astype(np.float32)))

    def _build_window_vectors(
        self,
        priors: np.ndarray,
        labels: np.ndarray,
        membership: np.ndarray,
        emb: np.ndarray,
        report: PriorExtractionReport,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_clusters, largest_ratio, prior_entropy, prior_margin = self._cluster_share_stats(labels)
        n_clusters_norm = float(min(float(n_clusters) / float(self.num_known_classes), 1.0))
        boundary_ratio = self._boundary_ratio(
            labels=labels,
            membership=membership,
            emb=emb,
            hdbscan_fallback=report.hdbscan_fallback,
        )

        if report.all_noise_window:
            prior_entropy = 0.0
            prior_margin = 0.0
            largest_ratio = 0.0

        p_conf_mean = float(np.mean(priors[:, 0])) if priors.shape[0] > 0 else 0.0
        p_anom_mean = float(np.mean(priors[:, 1])) if priors.shape[0] > 0 else 0.0

        report.n_clusters = int(n_clusters)
        report.n_clusters_norm = n_clusters_norm
        report.largest_cluster_ratio = largest_ratio
        report.prior_entropy = prior_entropy
        report.prior_margin = prior_margin
        report.boundary_ratio = float(np.clip(boundary_ratio, 0.0, 1.0))
        report.p_conf_mean = float(np.clip(p_conf_mean, 0.0, 1.0))
        report.p_anom_mean = float(np.clip(p_anom_mean, 0.0, 1.0))

        prior_vec = np.asarray(
            [
                report.p_conf_mean,
                report.p_anom_mean,
                report.n_clusters_norm,
                report.largest_cluster_ratio,
                report.prior_entropy,
                report.prior_margin,
            ],
            dtype=np.float32,
        )
        q = np.asarray(
            [
                float(report.all_noise_window),
                float(report.umap_fallback),
                float(report.hdbscan_fallback),
                report.n_clusters_norm,
                report.largest_cluster_ratio,
                report.prior_entropy,
                report.prior_margin,
                report.boundary_ratio,
            ],
            dtype=np.float32,
        )
        prior_vec = np.nan_to_num(prior_vec, nan=0.0, posinf=0.0, neginf=0.0)
        q = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
        prior_vec = np.clip(prior_vec, 0.0, 1.0)
        q = np.clip(q, 0.0, 1.0)
        return prior_vec, q

    def extract(self, window: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, PriorExtractionReport]:
        report = PriorExtractionReport()
        feats = build_window_features(window)

        emb, umap_fb, reason_umap = self._run_umap(feats)
        report.umap_fallback = umap_fb
        if reason_umap:
            report.reason = reason_umap

        labels, membership, outlier, hdb_fb, reason_hdb = self._run_hdbscan(emb)
        report.hdbscan_fallback = hdb_fb
        if reason_hdb:
            report.reason = f"{report.reason};{reason_hdb}" if report.reason else reason_hdb

        p_density, density_fb = self._density_prior(emb)
        report.density_fallback = density_fb

        priors = self._build_priors(labels, membership, outlier, p_density)
        report.all_noise_window = bool(np.all(labels == -1))
        prior_vec, q = self._build_window_vectors(
            priors=priors,
            labels=labels,
            membership=membership,
            emb=emb,
            report=report,
        )
        return priors, prior_vec, q, report


def extract_priors_from_window(
    window: np.ndarray, extractor: UmapHdbscanPriorExtractor = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    ext = extractor or UmapHdbscanPriorExtractor()
    priors, prior_vec, q, report = ext.extract(window)
    return priors, prior_vec, q, report.to_dict()
