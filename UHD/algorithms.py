import numpy as np
import hdbscan
import umap
from sklearn.manifold import TSNE
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import adjusted_rand_score, accuracy_score
from simple_hdbscan import SimpleHDBSCAN as BaselineHDBSCAN

class BaseAlgorithm:
    def evaluate(self, y_true, y_pred):
        # Filter out noise points from accuracy calculation if needed
        # But usually we want to know if noise was correctly identified as noise (if y_true has noise)
        # y_true has -1 for noise. y_pred has -1 for noise.
        
        # ARI handles noise labels (-1) fine
        ari = adjusted_rand_score(y_true, y_pred)
        
        # For Accuracy: We need to map predicted clusters to true labels
        # Hungarian algorithm or simple majority vote matching
        mapped_preds = self._map_labels(y_true, y_pred)
        acc = accuracy_score(y_true, mapped_preds)
        
        return acc, ari
    
    def _map_labels(self, y_true, y_pred):
        # Map predicted clusters to the most frequent true label in that cluster
        # Noise (-1) should map to -1
        labels = np.unique(y_pred)
        new_preds = np.zeros_like(y_pred)
        
        for label in labels:
            if label == -1:
                new_preds[y_pred == label] = -1
                continue
                
            mask = (y_pred == label)
            true_labels_in_cluster = y_true[mask]
            
            # Remove -1 from true labels consideration for mapping if possible, 
            # unless the cluster is mostly noise
            valid_true = true_labels_in_cluster[true_labels_in_cluster != -1]
            
            if len(valid_true) > 0:
                # Find most common true label
                counts = np.bincount(valid_true.astype(int))
                most_common = np.argmax(counts)
                new_preds[mask] = most_common
            else:
                # Cluster contains only noise points
                new_preds[mask] = -1
                
        return new_preds

class SimpleHDBSCAN(BaseAlgorithm):
    def run(self, X, hint_noise_level=None, hint_loss_rate=None, hint_interleaving_rate=None):
        est_noise = 0.0 if hint_noise_level is None else float(hint_noise_level)
        if est_noise >= 0.5:
            min_cluster_size = 210
            min_samples = 11
        elif est_noise >= 0.3:
            min_cluster_size = 170
            min_samples = 6
        elif est_noise >= 0.1:
            min_cluster_size = 180
            min_samples = 7
        else:
            min_cluster_size = 170
            min_samples = 5
        clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
        labels = clusterer.fit_predict(X)
        return labels


class AdaptiveHDBSCAN(BaseAlgorithm):
    def run(self, X, hint_noise_level=None, hint_loss_rate=None, hint_interleaving_rate=None):
        est_noise = 0.0 if hint_noise_level is None else float(hint_noise_level)
        X_feat = _physics_transform(X, include_toa=True)
        X_scaled = RobustScaler().fit_transform(X_feat)
        target_clusters = 5
        n = X_scaled.shape[0]

        if est_noise < 0.05:
            min_cluster_sizes = [
                max(20, int(0.03 * n)),
                max(30, int(0.045 * n)),
            ]
            min_samples_list = [10, 15]
        elif est_noise < 0.30:
            min_cluster_sizes = [
                max(30, int(0.05 * n)),
                max(50, int(0.08 * n)),
            ]
            min_samples_list = [10, 15]
        else:
            min_cluster_sizes = [
                max(60, int(0.12 * n)),
                max(90, int(0.18 * n)),
            ]
            min_samples_list = [8, 12]

        best_labels = None
        best_score = -float("inf")

        for mcs in min_cluster_sizes:
            for ms in min_samples_list:
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=int(mcs),
                    min_samples=int(ms),
                )
                labels = clusterer.fit_predict(X_scaled)
                unique = np.unique(labels)
                n_clusters = int(len(unique[unique != -1]))
                if n_clusters < 2:
                    continue
                score = -abs(n_clusters - target_clusters) * 50.0
                try:
                    score += float(clusterer.relative_validity_) * 20.0
                except Exception:
                    pass
                if score > best_score:
                    best_score = score
                    best_labels = labels

        if best_labels is None:
            fallback = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=5)
            best_labels = fallback.fit_predict(X_scaled)

        return best_labels


class TSNE_DBSCAN(BaseAlgorithm):
    def run(self, X, hint_noise_level=None, hint_loss_rate=None, hint_interleaving_rate=None):
        est_noise = 0.0 if hint_noise_level is None else float(hint_noise_level)
        if est_noise >= 0.35:
            X_scaled = StandardScaler().fit_transform(X)
            perplexity = 20
            best_labels = None
            best_score = -float('inf')
            best_eps = None
            best_min_samples = None
            tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
            X_emb = tsne.fit_transform(X_scaled)
            candidate_eps = [1.4, 1.8, 2.2]
            candidate_min_samples = [8, 12, 16]
            for eps in candidate_eps:
                for min_samples in candidate_min_samples:
                    db = DBSCAN(eps=eps, min_samples=min_samples)
                    labels = db.fit_predict(X_emb)
                    unique = np.unique(labels)
                    n_clusters = len(unique[unique != -1])
                    if n_clusters < 2:
                        continue
                    score = -abs(n_clusters - 5)
                    if score > best_score:
                        best_score = score
                        best_labels = labels
                        best_eps = eps
                        best_min_samples = min_samples
            if best_labels is None:
                best_eps = 2.0
                best_min_samples = 10
                db = DBSCAN(eps=best_eps, min_samples=best_min_samples)
                best_labels = db.fit_predict(X_emb)
            return best_labels
        elif est_noise >= 0.25:
            X_scaled = StandardScaler().fit_transform(X)
            perplexity = 26
            eps = 2.6
            min_samples = 12
        else:
            X_scaled = StandardScaler().fit_transform(X)
            perplexity = 30
            eps = 3.0
            min_samples = 10
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
        X_emb = tsne.fit_transform(X_scaled)
        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels = db.fit_predict(X_emb)
        return labels

from sklearn.neighbors import LocalOutlierFactor, KNeighborsClassifier

from umap_adaptive_hdbscan import _physics_transform

class UMAP_AdaptiveHDBSCAN(BaseAlgorithm):
    def run(self, X, hint_noise_level=None, hint_loss_rate=None, hint_interleaving_rate=None):
        # Optimization: Multi-level filtering mechanism (Noise Filtering)
        # Level 1: Pre-filtering with Local Outlier Factor
        # Aggressive contamination to ensure clean manifold learning
        est_noise = 0.0 if hint_noise_level is None else float(hint_noise_level)
        est_inter = 0.2 if hint_interleaving_rate is None else float(hint_interleaving_rate)
        contamination = np.clip(est_noise + 0.25 * est_inter, 0.05, 0.35)
        if est_noise is not None and 0.15 <= est_noise < 0.35:
            contamination = float(np.clip(contamination * 0.9, 0.05, 0.28))
        if est_noise is not None and est_noise >= 0.35:
            contamination = min(contamination, 0.25)
        lof_n = 26 if (est_noise is not None and est_noise >= 0.35) else 25
        lof = LocalOutlierFactor(n_neighbors=lof_n, contamination=contamination)
        is_inlier = lof.fit_predict(X) == 1
        
        X_clean = X[is_inlier]
        indices_clean = np.where(is_inlier)[0]
        indices_outlier = np.where(~is_inlier)[0]
        
        # Scale clean data
        scaler = RobustScaler()
        X_clean_scaled = scaler.fit_transform(X_clean)
        
        # UMAP Reduction on clean data
        # Moderate n_neighbors
        nn = max(15, 50 - int(30 * contamination))
        md = 0.0 if not (est_noise is not None and est_noise >= 0.35) else 0.02
        met = 'euclidean' if not (est_noise is not None and est_noise >= 0.35) else 'euclidean'
        nc = 2 if not (est_noise is not None and est_noise >= 0.35) else 3
        is_complex = est_noise is not None and est_noise >= 0.35
        target_clusters = 5
        if is_complex:
            reducer0 = umap.UMAP(n_neighbors=nn, min_dist=md, n_components=nc, random_state=42, metric=met)
            X_clean_emb0 = reducer0.fit_transform(X_clean_scaled)
            best_labels_clean = None
            best_score = -float('inf')
            best_clusterer = None
            min_cluster_sizes = [20, 30, 40, 50]
            min_samples_list = [10, 15, 20]
            for mcs in min_cluster_sizes:
                for ms in min_samples_list:
                    c0 = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms, prediction_data=True)
                    l0 = c0.fit_predict(X_clean_emb0)
                    u0 = np.unique(l0)
                    n0 = len(u0[u0 != -1])
                    if n0 < 2:
                        continue
                    s0 = (-abs(n0 - target_clusters) * 50) + (1000.0 if n0 == target_clusters else 0.0)
                    try:
                        s0 += c0.relative_validity_ * 20
                    except:
                        pass
                    if s0 > best_score:
                        best_score = s0
                        best_labels_clean = l0
                        best_clusterer = c0
            if best_labels_clean is None:
                best_clusterer = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=5, prediction_data=True)
                best_labels_clean = best_clusterer.fit_predict(X_clean_emb0)
            reducer = umap.UMAP(n_neighbors=nn, min_dist=md, n_components=nc, random_state=42, metric=met, target_metric='categorical', target_weight=0.15)
            X_clean_emb = reducer.fit_transform(X_clean_scaled, y=best_labels_clean)
            best_labels_clean = None
            best_score = -float('inf')
            best_clusterer = None
            for mcs in min_cluster_sizes:
                for ms in min_samples_list:
                    c1 = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms, prediction_data=True)
                    l1 = c1.fit_predict(X_clean_emb)
                    u1 = np.unique(l1)
                    n1 = len(u1[u1 != -1])
                    if n1 < 2:
                        continue
                    s1 = (-abs(n1 - target_clusters) * 50) + (1000.0 if n1 == target_clusters else 0.0)
                    try:
                        s1 += c1.relative_validity_ * 20
                    except:
                        pass
                    if s1 > best_score:
                        best_score = s1
                        best_labels_clean = l1
                        best_clusterer = c1
            if best_labels_clean is None:
                best_clusterer = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=5, prediction_data=True)
                best_labels_clean = best_clusterer.fit_predict(X_clean_emb)
            clusterer = best_clusterer
        else:
            reducer = umap.UMAP(n_neighbors=nn, min_dist=md, n_components=nc, random_state=42, metric=met)
            X_clean_emb = reducer.fit_transform(X_clean_scaled)
            best_labels_clean = None
            best_score = -float('inf')
            best_clusterer = None
            min_cluster_sizes = [15, 20, 30, 40]
            min_samples_list = [5, 10]
            for mcs in min_cluster_sizes:
                for ms in min_samples_list:
                    c = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms, prediction_data=True)
                    l = c.fit_predict(X_clean_emb)
                    u = np.unique(l)
                    n = len(u[u != -1])
                    if n < 2:
                        continue
                    s = (-abs(n - target_clusters) * 50) + (1000.0 if n == target_clusters else 0.0)
                    try:
                        s += c.relative_validity_ * 20
                    except:
                        pass
                    if s > best_score:
                        best_score = s
                        best_labels_clean = l
                        best_clusterer = c
            if best_labels_clean is None:
                best_clusterer = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=5, prediction_data=True)
                best_labels_clean = best_clusterer.fit_predict(X_clean_emb)
            clusterer = best_clusterer
            
        unique_signal = np.unique(best_labels_clean[best_labels_clean != -1])
        n_signal_clusters = len(unique_signal)
        use_kmeans_fallback = (n_signal_clusters != target_clusters)
        if use_kmeans_fallback:
            mask_signal = best_labels_clean != -1
            if int(np.sum(mask_signal)) >= target_clusters:
                X_km = X_clean_emb[mask_signal]
            else:
                X_km = X_clean_emb
                mask_signal = np.ones(len(X_clean_emb), dtype=bool)
            km = KMeans(n_clusters=target_clusters, random_state=42, n_init=10)
            km_labels = km.fit_predict(X_km)
            best_labels_clean_km = np.full(len(best_labels_clean), -1)
            best_labels_clean_km[np.where(mask_signal)[0]] = km_labels
            best_labels_clean = best_labels_clean_km
            kmeans_centers = km.cluster_centers_
        else:
            kmeans_centers = None

        final_labels = np.full(len(X), -1)
        final_labels[indices_clean] = best_labels_clean
        
        X_all_scaled = scaler.transform(X)
        X_emb = reducer.transform(X_all_scaled)
        
        if not use_kmeans_fallback:
            try:
                ap_labels, ap_strengths = hdbscan.approximate_predict(clusterer, X_emb)
            except Exception:
                ap_labels = np.full(len(X), -1)
                ap_strengths = np.zeros(len(X))
        else:
            ap_labels = np.full(len(X), -1)
            ap_strengths = np.zeros(len(X))
        
        assign_thr = float(np.clip(0.58 + 0.20 * contamination, 0.50, 0.80))
        knn_ratio_thr = float(np.clip(0.78 + 0.20 * contamination, 0.75, 0.93))
        if est_noise is not None and 0.2 <= est_noise < 0.35:
            assign_thr = float(np.clip(assign_thr + 0.02, 0.55, 0.82))
            knn_ratio_thr = float(np.clip(knn_ratio_thr + 0.02, 0.78, 0.95))
        if est_noise is not None and est_noise >= 0.35:
            assign_thr = float(np.clip(assign_thr + 0.03, 0.55, 0.85))
            knn_ratio_thr = float(np.clip(knn_ratio_thr + 0.03, 0.78, 0.95))
        
        centers = {}
        radii = {}
        if len(indices_clean) > 0:
            valid = best_labels_clean != -1
            labs = np.unique(best_labels_clean[valid])
            for l in labs:
                pts = X_clean_emb[best_labels_clean == l]
                if pts.shape[0] > 0:
                    c = np.median(pts, axis=0)
                    d = np.linalg.norm(pts - c, axis=1)
                    r = np.percentile(d, 95.0 if is_complex else 88.0)
                    centers[int(l)] = c
                    radii[int(l)] = r
        if len(indices_outlier) > 0 and len(np.unique(best_labels_clean[best_labels_clean != -1])) > 0:
            mask_valid = best_labels_clean != -1
            X_train = X_clean_emb[mask_valid] if is_complex else X_clean[mask_valid]
            y_train = best_labels_clean[mask_valid]
            
            if len(X_train) > 0:
                k = max(5, int(15 * (1.0 - contamination)))
                if est_noise is not None and est_noise >= 0.35:
                    k = max(5, int(12 * (1.0 - contamination)))
                knn = KNeighborsClassifier(n_neighbors=k)
                knn.fit(X_train, y_train)
                
                X_outliers = X_emb[indices_outlier] if is_complex else X[indices_outlier]
                
                alpha = 1.0
                margin_factor = 0.0
                for idx_pos, idx in enumerate(indices_outlier):
                    if not use_kmeans_fallback:
                        pl = int(ap_labels[idx])
                        ps = float(ap_strengths[idx])
                        if pl != -1 and ps >= assign_thr:
                            ept = X_emb[idx]
                            if pl in centers:
                                if ps >= 0.80:
                                    final_labels[idx] = pl
                                else:
                                    d_pl = np.linalg.norm(ept - centers[pl])
                                    ok = (d_pl <= alpha * radii[pl])
                                    if ok:
                                        final_labels[idx] = pl
                            else:
                                final_labels[idx] = pl
                            continue

                        neighbors_idx = knn.kneighbors(X_outliers[idx_pos].reshape(1, -1), return_distance=False)[0]
                        neighbors_labels = y_train[neighbors_idx]
                        if neighbors_labels.size > 0:
                            vals, counts = np.unique(neighbors_labels, return_counts=True)
                            j = int(np.argmax(counts))
                            maj_label = int(vals[j])
                            maj_ratio = float(counts[j]) / float(neighbors_labels.size)
                            if maj_ratio >= knn_ratio_thr:
                                ept = X_emb[idx]
                                if maj_label in centers:
                                    d_ml = np.linalg.norm(ept - centers[maj_label])
                                    ok = (d_ml <= alpha * radii[maj_label])
                                    if ok:
                                        final_labels[idx] = maj_label
                                else:
                                    final_labels[idx] = maj_label

                    if use_kmeans_fallback and kmeans_centers is not None:
                        ept = X_emb[idx]
                        dists = np.linalg.norm(kmeans_centers - ept, axis=1)
                        nearest = int(np.argmin(dists))
                        radius_mult = 1.35 if is_complex else 1.15
                        if nearest in radii and float(dists[nearest]) <= float(radii[nearest]) * radius_mult:
                            final_labels[idx] = nearest
        
        if est_noise is not None and est_noise >= 0.2:
            mask_non_noise = final_labels != -1
            labels_non_noise = final_labels[mask_non_noise]
            if labels_non_noise.size > 0:
                counts = np.bincount(labels_non_noise.astype(int))
                total_n = len(final_labels)
                if est_noise < 0.35:
                    min_size = max(15, int(0.015 * total_n))
                else:
                    min_size = max(10, int(0.01 * total_n))
                for cid, cnt in enumerate(counts):
                    if cnt < min_size:
                        final_labels[final_labels == cid] = -1
        
        X_all_scaled = scaler.transform(X)
        X_emb = reducer.transform(X_all_scaled)
        self.last_outliers_indices = indices_outlier
        self.last_inliers_indices = indices_clean
        
        return final_labels, X_emb


class KNN_HDBSCAN_NoUMAP(BaseAlgorithm):
    def run(self, X, hint_noise_level=None, hint_loss_rate=None, hint_interleaving_rate=None):
        est_noise = 0.0 if hint_noise_level is None else float(hint_noise_level)

        base = BaselineHDBSCAN()
        base_labels = base.run(
            X,
            hint_noise_level=hint_noise_level,
            hint_loss_rate=hint_loss_rate,
            hint_interleaving_rate=hint_interleaving_rate,
        )

        labels = np.asarray(base_labels, dtype=int)

        indices_outlier = np.where(labels == -1)[0]
        indices_clean = np.where(labels != -1)[0]

        self.last_outliers_indices = indices_outlier
        self.last_inliers_indices = indices_clean

        if indices_outlier.size == 0 or indices_clean.size == 0:
            return labels

        if est_noise >= 0.25:
            X_used = X[:, [0, 1, 3]]
        else:
            X_used = X[:, :5]
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X_used)

        X_train = X_scaled[indices_clean]
        y_train = labels[indices_clean]
        X_outliers = X_scaled[indices_outlier]

        k = max(5, int(14 * (1.0 - est_noise)))
        if est_noise >= 0.35:
            k = max(5, int(10 * (1.0 - est_noise)))

        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)

        for idx_pos, idx in enumerate(indices_outlier):
            neighbors_idx = knn.kneighbors(
                X_outliers[idx_pos].reshape(1, -1), return_distance=False
            )[0]
            neighbors_labels = y_train[neighbors_idx]
            if neighbors_labels.size == 0:
                continue
            valid_neighbors = neighbors_labels[neighbors_labels != -1]
            if valid_neighbors.size == 0:
                continue
            vals, counts = np.unique(valid_neighbors, return_counts=True)
            j = int(np.argmax(counts))
            maj_label = int(vals[j])
            maj_ratio = float(counts[j]) / float(neighbors_labels.size)
            if maj_label != -1:
                if est_noise < 0.05:
                    thr = 0.60
                elif est_noise < 0.30:
                    thr = 0.65
                else:
                    thr = 0.70
                if maj_ratio >= thr:
                    labels[idx] = maj_label

        return labels
