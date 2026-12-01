"""
scripts/phase3_distances.py
===========================
Phase 3 — Distance Matrix Computation & Validation

Computes, validates, and visualises distance matrices for:
1. Euclidean Distance (on standardized scalar features)
2. Cosine Distance (on standardized scalar features)
3. Dynamic Time Warping (DTW) Distance (on ordered resampled trajectory sequences)

Saves matrices to:
- results/models/dist_euclidean.npy
- results/models/dist_cosine.npy
- results/models/dist_dtw.npy
- results/figures/distance_matrices_heatmap.png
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

from src.config_loader import PATHS
from src.distance_metrics import (
    compute_cosine_distance_matrix,
    compute_dtw_distance_matrix,
    compute_euclidean_distance_matrix,
    validate_distance_matrix,
)

logger = logging.getLogger(__name__)


def plot_distance_heatmaps(
    d_euc: np.ndarray,
    d_cos: np.ndarray,
    d_dtw: np.ndarray,
    out_path: Path,
):
    """Plot side-by-side heatmaps of the 3 distance matrices."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    sns.heatmap(d_euc, ax=axes[0], cmap="viridis", cbar=True)
    axes[0].set_title("Euclidean Distance Matrix (Features)", fontsize=11)
    axes[0].set_xlabel("Trip Index")
    axes[0].set_ylabel("Trip Index")

    sns.heatmap(d_cos, ax=axes[1], cmap="magma", cbar=True)
    axes[1].set_title("Cosine Distance Matrix (Features)", fontsize=11)
    axes[1].set_xlabel("Trip Index")
    axes[1].set_ylabel("Trip Index")

    sns.heatmap(d_dtw, ax=axes[2], cmap="plasma", cbar=True)
    axes[2].set_title("DTW Distance Matrix (Trajectories)", fontsize=11)
    axes[2].set_xlabel("Trip Index")
    axes[2].set_ylabel("Trip Index")

    plt.suptitle("Comparative Distance Matrices for Travel Pattern Grouping", fontsize=14, y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Heatmap figure saved to: {out_path}")


def main():
    print("=" * 70)
    print("  Phase 3: Distance Metric Computation & Validation")
    print("=" * 70)

    processed_dir = PATHS["processed_data"]
    models_dir = PATHS["models"]
    figures_dir = PATHS["figures"]

    features_csv = processed_dir / "trip_features.csv"
    trajectories_npy = processed_dir / "trip_trajectories_resampled.npy"

    if not features_csv.exists() or not trajectories_npy.exists():
        print("Required processed files not found. Please run scripts/phase2_preprocess.py first.")
        sys.exit(1)

    print(f"Loading features from: {features_csv}")
    features_df = pd.read_csv(features_csv)
    print(f"Loading trajectory tensor from: {trajectories_npy}")
    trajectories = np.load(trajectories_npy)

    n_trips = len(features_df)
    print(f"Loaded {n_trips} trips with {trajectories.shape[1]} points each.\n")

    # 1. Euclidean Distance
    print("1. Computing Euclidean Distance Matrix...")
    dist_euclidean, scaler = compute_euclidean_distance_matrix(features_df)
    validate_distance_matrix(dist_euclidean)
    print(f"   ✓ Shape: {dist_euclidean.shape}, Min: {dist_euclidean.min():.4f}, Max: {dist_euclidean.max():.4f}, Mean: {dist_euclidean.mean():.4f}")

    # 2. Cosine Distance
    print("2. Computing Cosine Distance Matrix...")
    dist_cosine, _ = compute_cosine_distance_matrix(features_df)
    validate_distance_matrix(dist_cosine)
    print(f"   ✓ Shape: {dist_cosine.shape}, Min: {dist_cosine.min():.4f}, Max: {dist_cosine.max():.4f}, Mean: {dist_cosine.mean():.4f}")

    # 3. Dynamic Time Warping (DTW)
    print("3. Computing Dynamic Time Warping (DTW) Distance Matrix...")
    dist_dtw = compute_dtw_distance_matrix(trajectories, point_metric="euclidean")
    validate_distance_matrix(dist_dtw)
    print(f"   ✓ Shape: {dist_dtw.shape}, Min: {dist_dtw.min():.4f}, Max: {dist_dtw.max():.4f}, Mean: {dist_dtw.mean():.4f}")

    # Save distance matrices
    euc_path = models_dir / "dist_euclidean.npy"
    cos_path = models_dir / "dist_cosine.npy"
    dtw_path = models_dir / "dist_dtw.npy"

    np.save(euc_path, dist_euclidean)
    np.save(cos_path, dist_cosine)
    np.save(dtw_path, dist_dtw)

    print(f"\nSaved distance matrices to:\n  - {euc_path}\n  - {cos_path}\n  - {dtw_path}")

    # Plot heatmaps
    plot_path = figures_dir / "distance_matrices_heatmap.png"
    plot_distance_heatmaps(dist_euclidean, dist_cosine, dist_dtw, plot_path)

    print("\n✓ Phase 3 completed successfully!")


if __name__ == "__main__":
    main()
