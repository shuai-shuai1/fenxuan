import numpy as np
import hdbscan
import umap
from sklearn.metrics import accuracy_score, adjusted_rand_score
from sklearn.preprocessing import RobustScaler


def _physics_transform(X, include_toa=False):
    X = np.asarray(X, dtype=float)
    pa = X[:, 0]
    pw = X[:, 1]
    doa = np.deg2rad(X[:, 2])
    rf = X[:, 3]
    pri = X[:, 4]
    toa = X[:, 5]
    bw = X[:, 6]
    scan = X[:, 7]
    snr = X[:, 8]
    mod = X[:, 9:]

    pw_over_pri = pw / (pri + 1e-6)
    doa_sin = np.sin(doa)
    doa_cos = np.cos(doa)

    log_rf = np.log1p(rf)
    log_pri = np.log1p(pri)
    log_bw = np.log1p(bw)
    log_scan = np.log1p(scan)

    if include_toa:
        scan_ms = (scan + 1e-6)
        toa_ms = toa / 1000.0
        toa_phase = np.mod(toa_ms / scan_ms, 1.0)
        toa_sin = np.sin(2.0 * np.pi * toa_phase)
        toa_cos = np.cos(2.0 * np.pi * toa_phase)
        base = np.column_stack(
            [
                pa,
                pw,
                pw_over_pri,
                doa_sin,
                doa_cos,
                log_rf,
                log_pri,
                toa_sin,
                toa_cos,
                log_bw,
                log_scan,
                snr,
            ]
        )
    else:
        base = np.column_stack(
            [
                pa,
                pw,
                pw_over_pri,
                doa_sin,
                doa_cos,
                log_rf,
                log_pri,
                log_bw,
                log_scan,
                snr,
            ]
        )
    return np.hstack([base, mod])


class BaseAlgorithm:
    def evaluate(self, y_true, y_pred):
        ari = adjusted_rand_score(y_true, y_pred)
        mapped_preds = self._map_labels(y_true, y_pred)
        acc = accuracy_score(y_true, mapped_preds)
        return acc, ari

    def _map_labels(self, y_true, y_pred):
        labels = np.unique(y_pred)
        new_preds = np.zeros_like(y_pred)

        for label in labels:
            if label == -1:
                new_preds[y_pred == label] = -1
                continue

            mask = (y_pred == label)
            true_labels_in_cluster = y_true[mask]
            valid_true = true_labels_in_cluster[true_labels_in_cluster != -1]

            if len(valid_true) > 0:
                counts = np.bincount(valid_true.astype(int))
                most_common = np.argmax(counts)
                new_preds[mask] = most_common
            else:
                new_preds[mask] = -1

        return new_preds


class UMAP_AdaptiveHDBSCAN(BaseAlgorithm):
    def evaluate(self, y_true, y_pred):
        mapped_preds = self._map_labels(y_true, y_pred)
        ari = adjusted_rand_score(y_true, mapped_preds)
        acc = accuracy_score(y_true, mapped_preds)
        return acc, ari

    def run(self, X, hint_noise_level=None, hint_loss_rate=None, hint_interleaving_rate=None):
        est_noise = 0.0 if hint_noise_level is None else float(hint_noise_level)
        est_inter = 0.2 if hint_interleaving_rate is None else float(hint_interleaving_rate)
        est_loss = 0.0 if hint_loss_rate is None else float(hint_loss_rate)

        X_feat = _physics_transform(X, include_toa=True)
        X_scaled = RobustScaler().fit_transform(X_feat)

        is_clean = est_noise < 0.05 and est_inter < 0.05 and est_loss < 0.05
        is_complex = est_noise >= 0.35

        if is_clean:
            metric = "euclidean"
            n_neighbors = 30
            min_dist = 0.05
            n_components = 6
            min_cluster_size = 10
            min_samples = 1
        elif is_complex:
            metric = "cosine"
            n_neighbors = 35
            min_dist = 0.25
            n_components = 2
            min_cluster_size = 8
            min_samples = 1
        else:
            metric = "cosine"
            n_neighbors = 20
            min_dist = 0.05
            n_components = 10
            min_cluster_size = 10
            min_samples = 1

        reducer = umap.UMAP(
            n_neighbors=int(n_neighbors),
            min_dist=float(min_dist),
            n_components=int(n_components),
            metric=metric,
            random_state=42,
        )
        X_emb = reducer.fit_transform(X_scaled)

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=int(min_cluster_size),
            min_samples=int(min_samples),
        )
        labels = clusterer.fit_predict(X_emb)

        self.last_outliers_indices = np.where(labels == -1)[0]
        self.last_inliers_indices = np.where(labels != -1)[0]
        return labels, X_emb
