"""
scripts/phase4_clustering.py
============================
Phase 4 — Hierarchical Clustering Execution & Visualization

Performs Agglomerative Hierarchical Clustering across Euclidean, DTW, and Cosine
distance matrices:
1. Fits clustering with k=3 as the baseline experiment.
2. Performs sweeps across k in [2, 3, 4, 5, 6, 7, 8].
3. Saves cluster assignments to:
   - results/models/cluster_assignments_k3.csv
   - results/models/cluster_sweep_results.csv
4. Visualizes cluster distributions and saves to:
   - results/figures/cluster_distribution_k3.png
   - results/figures/cluster_trajectories_map_preview.png
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.clustering import (
    fit_hierarchical_clustering,
    run_clustering_across_metrics,
    sweep_cluster_counts,
)
from src.config_loader import cfg, PATHS

logger = logging.getLogger(__name__)


def plot_cluster_distributions(assignments_df: pd.DataFrame, out_path: Path):
    """Plot bar charts comparing cluster size distributions across the 3 metrics."""
    metrics = ["Euclidean", "Cosine", "DTW"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

    palette = sns.color_palette("Set2")

    for idx, metric in enumerate(metrics):
        col = f"cluster_{metric.lower()}"
        counts = assignments_df[col].value_counts().sort_index()
        axes[idx].bar([f"Cluster {c}" for c in counts.index], counts.values, color=palette[idx])
        axes[idx].set_title(f"{metric} (k=3)", fontsize=12)
        axes[idx].set_ylabel("Number of Trips" if idx == 0 else "")
        axes[idx].set_xlabel("Assigned Cluster")
        for i, v in enumerate(counts.values):
            axes[idx].text(i, v + 1, str(v), ha="center", fontsize=9, fontweight="bold")

    plt.suptitle("Cluster Distribution Comparison (k=3 Clusters)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Cluster distribution chart saved to: {out_path}")


def plot_spatial_cluster_preview(features_df: pd.DataFrame, out_path: Path):
    """Scatter preview of start vs end locations colored by cluster assignment."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metrics = ["Euclidean", "Cosine", "DTW"]

    for idx, metric in enumerate(metrics):
        col = f"cluster_{metric.lower()}"
        scatter = axes[idx].scatter(
            features_df["start_lon"],
            features_df["start_lat"],
            c=features_df[col],
            cmap="viridis",
            alpha=0.8,
            s=40,
            edgecolors="k",
            linewidth=0.5,
        )
        axes[idx].set_title(f"{metric} Clusters (Spatial Origins)", fontsize=11)
        axes[idx].set_xlabel("Start Longitude")
        axes[idx].set_ylabel("Start Latitude")
        fig.colorbar(scatter, ax=axes[idx], label="Cluster ID")

    plt.suptitle("Trip Spatial Distribution by Cluster (k=3)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Spatial cluster preview saved to: {out_path}")


def main():
    print("=" * 70)
    print("  Phase 4: Agglomerative Hierarchical Clustering")
    print("=" * 70)

    processed_dir = PATHS["processed_data"]
    models_dir = PATHS["models"]
    figures_dir = PATHS["figures"]

    features_csv = processed_dir / "trip_features.csv"
    euc_path = models_dir / "dist_euclidean.npy"
    cos_path = models_dir / "dist_cosine.npy"
    dtw_path = models_dir / "dist_dtw.npy"

    for path in [features_csv, euc_path, cos_path, dtw_path]:
        if not path.exists():
            print(f"Missing required input file: {path}. Please run previous phases first.")
            sys.exit(1)

    features_df = pd.read_csv(features_csv)
    dist_matrices = {
        "Euclidean": np.load(euc_path),
        "Cosine": np.load(cos_path),
        "DTW": np.load(dtw_path),
    }

    n_trips = len(features_df)
    print(f"Loaded {n_trips} trips and 3 distance matrices.\n")

    # 1. Baseline Clustering: k = 3
    print("Running baseline Agglomerative Clustering (k=3, average linkage)...")
    cluster_k3 = run_clustering_across_metrics(dist_matrices, n_clusters=3, linkage="average")

    assignments_df = features_df[["trip_id", "user_id", "total_distance_m", "duration_s", "avg_speed_ms", "num_stops"]].copy()
    for metric_name, labels in cluster_k3.items():
        col_name = f"cluster_{metric_name.lower()}"
        assignments_df[col_name] = labels
        features_df[col_name] = labels
        counts = dict(pd.Series(labels).value_counts())
        print(f"  - {metric_name:10s} (k=3): {counts}")

    out_k3_csv = models_dir / "cluster_assignments_k3.csv"
    assignments_df.to_csv(out_k3_csv, index=False)
    print(f"\nSaved k=3 cluster assignments to: {out_k3_csv}")

    # 2. Cluster Count Sweep: k in [2, 3, 4, 5, 6, 7, 8]
    sweep_range = cfg.get("clustering", {}).get("n_clusters_range", [2, 3, 4, 5, 6, 7, 8])
    print(f"\nPerforming cluster count sweep across k = {sweep_range}...")
    sweep_rows = []

    for metric_name, dist_matrix in dist_matrices.items():
        k_results = sweep_cluster_counts(dist_matrix, cluster_range=sweep_range, linkage="average")
        for k, labels in k_results.items():
            for idx, trip_id in enumerate(features_df["trip_id"]):
                sweep_rows.append({
                    "trip_id": trip_id,
                    "metric": metric_name,
                    "k": k,
                    "cluster_id": labels[idx],
                })

    sweep_df = pd.DataFrame(sweep_rows)
    out_sweep_csv = models_dir / "cluster_sweep_results.csv"
    sweep_df.to_csv(out_sweep_csv, index=False)
    print(f"Saved cluster sweep assignments ({len(sweep_df)} records) to: {out_sweep_csv}")

    # 3. Generate Visualizations
    dist_plot_path = figures_dir / "cluster_distribution_k3.png"
    plot_cluster_distributions(assignments_df, dist_plot_path)

    spatial_plot_path = figures_dir / "cluster_trajectories_map_preview.png"
    plot_spatial_cluster_preview(features_df, spatial_plot_path)

    print("\n✓ Phase 4 completed successfully!")


if __name__ == "__main__":
    main()
