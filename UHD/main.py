import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap
from sklearn.preprocessing import RobustScaler
from data_generation import RadarSignalGenerator
from simple_hdbscan import SimpleHDBSCAN
from tsne_dbscan import TSNE_DBSCAN
from umap_adaptive_hdbscan import UMAP_AdaptiveHDBSCAN, _physics_transform
from algorithms import KNN_HDBSCAN_NoUMAP, AdaptiveHDBSCAN
from visualization import (
    organize_legacy_results,
    plot_3d_clusters,
    plot_comparisons,
    plot_umap_2d_comparison,
    plot_large_scale_runtime,
)

# Configure Chinese Font
plt.rcParams['font.sans-serif'] = ['SimHei']  # For Windows
plt.rcParams['axes.unicode_minus'] = False

RESULT_DIR = os.path.join(os.getcwd(), 'result')
os.makedirs(RESULT_DIR, exist_ok=True)

def _warmup_umap():
    rng = np.random.RandomState(0)
    X_dummy = rng.randn(200, 20)
    reducer = umap.UMAP(
        n_neighbors=10,
        min_dist=0.1,
        n_components=2,
        metric="euclidean",
        random_state=0,
    )
    reducer.fit(X_dummy)


def run_large_scale_speed_experiment():
    scenarios = [
        (0.2, "大数据量20%噪声", 0.10, 0.20),
    ]
    gen = RadarSignalGenerator(n_samples_per_class=2000)
    algs = {
        "HDBSCAN": SimpleHDBSCAN(),
        "T-SNE+DBSCAN": TSNE_DBSCAN(),
        "UMAP+KNN-HDBSCAN": UMAP_AdaptiveHDBSCAN(),
    }
    _warmup_umap()
    results = {
        "alg": [],
        "time": [],
        "accuracy": [],
        "ari": [],
        "n_samples": [],
    }
    print("Starting Large-Scale Runtime Experiment...")
    for noise, label, loss_rate, interleaving_rate in scenarios:
        X, y_true = gen.generate(
            noise_level=noise,
            loss_rate=loss_rate,
            interleaving_rate=interleaving_rate,
        )
        n_samples = len(X)
        print(f"Scenario {label}, samples={n_samples}")
        for name, alg in algs.items():
            start_time = time.time()
            if name == "UMAP+KNN-HDBSCAN":
                y_pred, _ = alg.run(
                    X,
                    hint_noise_level=noise,
                    hint_loss_rate=loss_rate,
                    hint_interleaving_rate=interleaving_rate,
                )
            elif name == "T-SNE+DBSCAN":
                y_pred = alg.run(
                    X,
                    hint_noise_level=noise,
                    hint_loss_rate=loss_rate,
                    hint_interleaving_rate=interleaving_rate,
                )
            else:
                y_pred = alg.run(
                    X,
                    hint_noise_level=noise,
                    hint_loss_rate=loss_rate,
                    hint_interleaving_rate=interleaving_rate,
                )
            duration = time.time() - start_time
            acc, ari = alg.evaluate(y_true, y_pred)
            print(
                f"[LargeScale] {name}: Acc={acc:.4f}, ARI={ari:.4f}, Time={duration:.4f}s"
            )
            results["alg"].append(name)
            results["time"].append(duration)
            results["accuracy"].append(acc)
            results["ari"].append(ari)
            results["n_samples"].append(n_samples)

    large_dir = os.path.join(RESULT_DIR, "large_scale")
    os.makedirs(large_dir, exist_ok=True)
    df_large = pd.DataFrame(results)
    df_large.to_csv(
        os.path.join(large_dir, "large_scale_runtime_results.csv"), index=False
    )
    plot_large_scale_runtime(df_large, large_dir)
    print("Large-Scale Runtime Experiment Completed.")

def run_experiment(skip_3d=False):
    scenarios = [
        (0.0, '0%', 0.00, 0.00),
        (0.2, '20%', 0.10, 0.20),
        (0.5, 'Complex', 0.20, 0.20)
    ]
    
    results = {
        'noise': [],
        'alg': [],
        'accuracy': [],
        'ari': [],
        'time': []
    }
    
    gen = RadarSignalGenerator()
    umap_2d_data = {}
    
    algs = {
        'HDBSCAN': SimpleHDBSCAN(),
        'T-SNE+DBSCAN': TSNE_DBSCAN(),
        'UMAP+KNN-HDBSCAN': UMAP_AdaptiveHDBSCAN()
    }
    
    organize_legacy_results(RESULT_DIR)
    _warmup_umap()
    run_id = time.strftime('%Y%m%d_%H%M%S')
    print("Starting Experiments...")
    
    for noise, label, loss_rate, interleaving_rate in scenarios:
        print(f"\n--- Scenario: Noise Level {label} ---")
        X, y_true = gen.generate(noise_level=noise, loss_rate=loss_rate, interleaving_rate=interleaving_rate)
        
        # Save one set of data for visualization (e.g., the 30% case or 20% case)
        # We will plot the 20% case as "Complex" representative or generating plots for all?
        # User asked for "Visualization results... Comparison". 
        # I'll save the 20% noise case for the detailed 3D plots.
        
        for name, alg in algs.items():
            start_time = time.time()
            if name == 'UMAP+KNN-HDBSCAN':
                y_pred, X_emb = alg.run(
                    X,
                    hint_noise_level=noise,
                    hint_loss_rate=loss_rate,
                    hint_interleaving_rate=interleaving_rate,
                )
            elif name == 'T-SNE+DBSCAN':
                y_pred = alg.run(
                    X,
                    hint_noise_level=noise,
                    hint_loss_rate=loss_rate,
                    hint_interleaving_rate=interleaving_rate,
                )
            elif name == 'HDBSCAN':
                y_pred = alg.run(
                    X,
                    hint_noise_level=noise,
                    hint_loss_rate=loss_rate,
                    hint_interleaving_rate=interleaving_rate,
                )
            else:
                y_pred = alg.run(X)
            duration = time.time() - start_time
            acc, ari = alg.evaluate(y_true, y_pred)
            
            print(f"{name}: Acc={acc:.4f}, ARI={ari:.4f}, Time={duration:.4f}s")
            
            results['noise'].append(label)
            results['alg'].append(name)
            results['accuracy'].append(acc)
            results['ari'].append(ari)
            results['time'].append(duration)
            
            if name == 'UMAP+KNN-HDBSCAN':
                mapped_pred = alg._map_labels(y_true, y_pred)
                X_feat_viz = _physics_transform(X, include_toa=True)
                X_scaled_viz = RobustScaler().fit_transform(X_feat_viz)
                est_noise = float(noise)
                est_inter = float(interleaving_rate)
                est_loss = float(loss_rate)
                if est_noise < 0.05 and est_inter < 0.05 and est_loss < 0.05:
                    n_neighbors_viz = 45
                    min_dist_viz = 0.03
                elif est_noise >= 0.35:
                    n_neighbors_viz = 30
                    min_dist_viz = 0.05
                else:
                    n_neighbors_viz = 38
                    min_dist_viz = 0.04
                reducer_viz = umap.UMAP(
                    n_neighbors=int(n_neighbors_viz),
                    min_dist=float(min_dist_viz),
                    n_components=2,
                    metric="euclidean",
                    random_state=2025,
                    target_metric="categorical",
                    target_weight=0.45,
                )
                X_2d = reducer_viz.fit_transform(X_scaled_viz, y=mapped_pred)
                umap_2d_data[label] = (X_2d, y_true, mapped_pred)
            
            if (not skip_3d) and label in {'0%', '20%', 'Complex'}:
                extra_mask = None
                if name == 'UMAP+KNN-HDBSCAN' and hasattr(alg, 'last_outliers_indices'):
                    extra_mask = np.zeros(len(X), dtype=bool)
                    extra_mask[alg.last_outliers_indices] = True
                radar_colors = {
                    gen.radar_types[0]: 'limegreen',
                    gen.radar_types[1]: 'dodgerblue',
                    gen.radar_types[2]: 'deepskyblue',
                    gen.radar_types[3]: 'orange',
                    gen.radar_types[4]: 'brown'
                }
                suffix = 'Complex' if label == 'Complex' else label.replace('%', '')
                label_str = '复杂条件' if label == 'Complex' else f'噪声{label}'
                scenario_dir = os.path.join(RESULT_DIR, suffix)
                if name == 'HDBSCAN':
                    alg_dir_name = 'HDBSCAN'
                elif name.startswith('T-SNE'):
                    alg_dir_name = 'TSNE'
                elif name.startswith('UMAP'):
                    alg_dir_name = 'UMAP'
                else:
                    alg_dir_name = 'Other'
                alg_dir = os.path.join(scenario_dir, alg_dir_name)
                os.makedirs(alg_dir, exist_ok=True)
                outpath = os.path.join(alg_dir, f"3d_{suffix}_{alg_dir_name}_{run_id}.png")
                if hasattr(alg, "_map_labels"):
                    labels_for_plot = alg._map_labels(y_true, y_pred)
                else:
                    labels_for_plot = y_pred
                plot_3d_clusters(
                    X,
                    labels_for_plot,
                    f"聚类结果 - {name} ({label_str})",
                    outpath,
                    label_names=gen.radar_types,
                    y_true=y_true,
                    extra_noise_mask=extra_mask,
                    color_map=radar_colors,
                    accuracy=acc,
                    ari=ari,
                )
                # Ground Truth once per scenario
                if name == 'HDBSCAN':
                    gt_dir = os.path.join(scenario_dir, 'GT')
                    os.makedirs(gt_dir, exist_ok=True)
                    outpath_gt = os.path.join(gt_dir, f"3d_{suffix}_GT_{run_id}.png")
                    plot_3d_clusters(
                        X,
                        y_true,
                        f"原始雷达信号 ({label_str})",
                        outpath_gt,
                        label_names=gen.radar_types,
                        color_map=radar_colors,
                    )

    for noise, label, loss_rate, interleaving_rate in scenarios:
        if label in umap_2d_data:
            X_2d, y_true_umap, y_pred_umap = umap_2d_data[label]
            radar_colors = {
                gen.radar_types[0]: 'limegreen',
                gen.radar_types[1]: 'dodgerblue',
                gen.radar_types[2]: 'deepskyblue',
                gen.radar_types[3]: 'orange',
                gen.radar_types[4]: 'brown'
            }
            suffix = 'Complex' if label == 'Complex' else label.replace('%', '')
            label_str = '复杂条件' if label == 'Complex' else f'噪声{label}'
            scenario_dir = os.path.join(RESULT_DIR, suffix)
            os.makedirs(scenario_dir, exist_ok=True)
            outpath_umap2d = os.path.join(scenario_dir, f"umap2d_{suffix}_UMAP_{run_id}.png")
            plot_umap_2d_comparison(
                X_2d,
                y_true_umap,
                y_pred_umap,
                gen.radar_types,
                radar_colors,
                f"UMAP二维嵌入对比 - {label_str}",
                outpath_umap2d,
            )

    # Save Results
    df_res = pd.DataFrame(results)
    df_res.to_csv(os.path.join(RESULT_DIR, 'experiment_results.csv'), index=False)
    
    # Plot Comparison Charts
    plot_comparisons(df_res, RESULT_DIR)
    
    print("\nExperiments Completed.")

if __name__ == "__main__":
    run_experiment()


def run_ablation_experiments():
    scenarios = [
        (0.0, "0%", 0.00, 0.00),
        (0.2, "20%", 0.10, 0.20),
        (0.5, "Complex", 0.20, 0.20),
    ]

    gen = RadarSignalGenerator()

    algs = {
        "UMAP+KNN-HDBSCAN": UMAP_AdaptiveHDBSCAN(),
        "HDBSCAN": SimpleHDBSCAN(),
        "KNN-HDBSCAN(无UMAP)": KNN_HDBSCAN_NoUMAP(),
        "Adaptive HDBSCAN": AdaptiveHDBSCAN(),
    }

    results = {
        "noise": [],
        "alg": [],
        "accuracy": [],
        "ari": [],
        "time": [],
    }

    print("Starting Ablation Experiments...")
    for noise, label, loss_rate, interleaving_rate in scenarios:
        print(f"\n--- Ablation Scenario: Noise Level {label} ---")
        X, y_true = gen.generate(
            noise_level=noise,
            loss_rate=loss_rate,
            interleaving_rate=interleaving_rate,
        )

        for name, alg in algs.items():
            start_time = time.time()
            y_pred_out = alg.run(
                X,
                hint_noise_level=noise,
                hint_loss_rate=loss_rate,
                hint_interleaving_rate=interleaving_rate,
            )
            if isinstance(y_pred_out, tuple):
                y_pred = y_pred_out[0]
            else:
                y_pred = y_pred_out
            duration = time.time() - start_time
            acc, ari = alg.evaluate(y_true, y_pred)
            print(
                f"[Ablation] {name}: Acc={acc:.4f}, ARI={ari:.4f}, Time={duration:.4f}s"
            )

            results["noise"].append(label)
            results["alg"].append(name)
            results["accuracy"].append(acc)
            results["ari"].append(ari)
            results["time"].append(duration)

    ablation_dir = os.path.join(RESULT_DIR, "ablation")
    os.makedirs(ablation_dir, exist_ok=True)
    df_ablation = pd.DataFrame(results)
    df_ablation.to_csv(
        os.path.join(ablation_dir, "ablation_results.csv"), index=False
    )
    plot_comparisons(df_ablation, ablation_dir)
    print("\nAblation Experiments Completed.")
