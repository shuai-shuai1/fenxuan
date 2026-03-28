import numpy as np
import hdbscan
from sklearn.metrics import adjusted_rand_score, accuracy_score
from sklearn.preprocessing import RobustScaler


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


class SimpleHDBSCAN(BaseAlgorithm):
    def run(self, X, hint_noise_level=None, hint_loss_rate=None, hint_interleaving_rate=None):
        est_noise = 0.0 if hint_noise_level is None else float(hint_noise_level)
        if est_noise >= 0.25:
            X_used = X[:, [0, 1, 3]]
        else:
            X_used = X[:, :5]
        X_scaled = RobustScaler().fit_transform(X_used)
        target_clusters = 5
        n = int(X_scaled.shape[0])

        if est_noise < 0.05:
            min_cluster_sizes = [
                max(20, int(0.03 * n)),
                max(30, int(0.045 * n)),
                max(40, int(0.06 * n)),
                max(50, int(0.075 * n)),
            ]
            min_samples_list = [3, 5, 7, 9]
        elif est_noise < 0.30:
            min_cluster_sizes = [
                max(35, int(0.06 * n)),
                max(55, int(0.09 * n)),
                max(75, int(0.12 * n)),
                max(95, int(0.15 * n)),
            ]
            min_samples_list = [7, 9, 11, 13]
        else:
            min_cluster_sizes = [
                max(80, int(0.18 * n)),
                max(120, int(0.25 * n)),
                max(160, int(0.32 * n)),
                max(200, int(0.40 * n)),
            ]
            min_samples_list = [10, 15, 20]

        best_labels = None
        best_score = -float("inf")
        if est_noise < 0.05:
            noise_weight = -5.0
        elif est_noise < 0.30:
            noise_weight = -15.0
        elif est_noise < 0.5:
            noise_weight = -10.0
        else:
            noise_weight = 10.0
        for mcs in sorted(set(int(v) for v in min_cluster_sizes)):
            for ms in min_samples_list:
                c = hdbscan.HDBSCAN(min_cluster_size=int(mcs), min_samples=int(ms))
                labels = c.fit_predict(X_scaled)
                unique = np.unique(labels)
                n_clusters = int(len(unique[unique != -1]))
                if n_clusters < 2:
                    continue
                noise_ratio = float(np.mean(labels == -1))
                rv = 0.0
                try:
                    rv = float(c.relative_validity_)
                except Exception:
                    rv = 0.0
                score = (-abs(n_clusters - target_clusters) * 80.0) + (rv * 25.0) + (noise_weight * noise_ratio)
                if score > best_score:
                    best_score = score
                    best_labels = labels

        if best_labels is None:
            if est_noise < 0.5:
                best_labels = hdbscan.HDBSCAN(
                    min_cluster_size=max(25, int(0.05 * n)),
                    min_samples=8,
                ).fit_predict(X_scaled)
            else:
                best_labels = hdbscan.HDBSCAN(
                    min_cluster_size=max(120, int(0.25 * n)),
                    min_samples=15,
                ).fit_predict(X_scaled)
        return best_labels

