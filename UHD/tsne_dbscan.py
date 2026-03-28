import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.metrics import accuracy_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler, StandardScaler


def _pdw_transform(X, mode="5d"):
    X = np.asarray(X, dtype=float)
    pa = X[:, 0]
    pw = X[:, 1]
    doa = np.deg2rad(X[:, 2])
    rf = X[:, 3]
    pri = X[:, 4]
    doa_sin = np.sin(doa)
    doa_cos = np.cos(doa)
    log_rf = np.log1p(rf)
    log_pri = np.log1p(pri)

    if mode == "3d":
        base = np.column_stack([pa, pw, log_rf])
    else:
        base = np.column_stack(
            [
                pa,
                pw,
                doa_sin,
                doa_cos,
                log_rf,
                log_pri,
            ]
        )
    return base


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


class TSNE_DBSCAN(BaseAlgorithm):
    def evaluate(self, y_true, y_pred):
        mapped_preds = self._map_labels(y_true, y_pred)
        ari = adjusted_rand_score(y_true, mapped_preds)
        acc = accuracy_score(y_true, mapped_preds)
        return acc, ari

    def run(self, X, hint_noise_level=None, hint_loss_rate=None, hint_interleaving_rate=None):
        est_noise = 0.0 if hint_noise_level is None else float(hint_noise_level)
        mode = "3d" if est_noise >= 0.35 else "5d"
        X_feat = _pdw_transform(X, mode=mode)
        X_scaled = StandardScaler().fit_transform(X_feat)

        if est_noise >= 0.35:
            perplexity = 22
            eps = 2.2
            min_samples = 14
        elif est_noise >= 0.15:
            perplexity = 26
            eps = 2.0
            min_samples = 16
        else:
            perplexity = 30
            eps = 1.8
            min_samples = 18

        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, init="pca", learning_rate="auto")
        X_emb = tsne.fit_transform(X_scaled)
        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels = db.fit_predict(X_emb)
        return labels
