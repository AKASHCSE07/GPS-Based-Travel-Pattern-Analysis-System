"""
scripts/phase5_evaluation.py
============================
Phase 5 — Evaluation and Metric Comparison

Tasks:
1. Load distance matrices (Euclidean, DTW, Cosine) and cluster assignments.
2. Check for transportation mode labels from GeoLife labels.txt.
   - If genuine labels overlap with trip timestamps, compute ARI & NMI.
   - If no labels match the current subset, explicitly report ARI/NMI as "N/A" (never fabricate).
3. Compute Silhouette Scores on precomputed distance matrices for k=3 and across sweeps k in [2..8].
4. Save comparison tables:
   - results/tables/metric_comparison_k3.csv
   - results/tables/metric_comparison_sweep.csv
5. Generate comparison charts:
   - results/figures/silhouette_score_comparison.png
   - results/figures/silhouette_sweep_curves.png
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
from src.data_loader import load_user_labels
from src.evaluation import (
    compute_silhouette_score,
    compute_supervised_metrics,
    evaluate_distance_metrics,
    evaluate_cluster_sweep,
)

logger = logging.getLogger(__name__)


def find_ground_truth_labels(features_df: pd.DataFrame, raw_dir: Path) -> list:
    """
    Attempt to match GeoLife time-interval transportation-mode labels
    to the trips in features_df.
    Returns a list of label strings (or None for unlabelled trips).
    """
    labels = []
    user_label_cache = {}

    for _, row in features_df.iterrows():
        uid = str(row["user_id"])
        trip_start = pd.to_datetime(row["start_time"])
        trip_end = pd.to_datetime(row["end_time"])

        if uid not in user_label_cache:
            user_label_cache[uid] = load_user_labels(raw_dir, uid)

        ldf = user_label_cache[uid]
        assigned_mode = None
        if ldf is not None and not ldf.empty:
            # Check for overlapping interval
            overlap = ldf[(ldf["start_time"] <= trip_end) & (ldf["end_time"] >= trip_start)]
            if not overlap.empty:
                assigned_mode = overlap["mode"].iloc[0]

        labels.append(assigned_mode)

    return labels


def plot_silhouette_comparison(comparison_df: pd.DataFrame, out_path: Path):
    """Plot bar chart comparing Silhouette scores across Euclidean, DTW, and Cosine for k=3."""
    fig, ax = plt.subplots(figsize=(8, 5))
    metrics = comparison_df["Metric"].tolist()
    scores = comparison_df["Silhouette Score"].astype(float).tolist()

    bars = ax.bar(metrics, scores, color=["#4e79a7", "#f28e2c", "#e15759"], width=0.5, edgecolor="black")
    ax.set_ylabel("Silhouette Score (Higher is Better)", fontsize=11)
    ax.set_title("Cluster Separation Quality by Distance Metric (k=3)", fontsize=13)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bar, score in zip(bars, scores):
        y_pos = bar.get_height() + (0.01 if score >= 0 else -0.03)
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{score:.4f}", ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Silhouette comparison plot saved to: {out_path}")


def plot_silhouette_sweep_curves(sweep_eval_df: pd.DataFrame, out_path: Path):
    """Plot line curves of Silhouette score across k in [2..8] for each distance metric."""
    fig, ax = plt.subplots(figsize=(10, 5))

    for metric, grp in sweep_eval_df.groupby("Metric"):
        k_vals = grp["Number of Clusters"].astype(int)
        s_vals = grp["Silhouette Score"].astype(float)
        ax.plot(k_vals, s_vals, marker="o", label=metric, linewidth=2)

    ax.set_xlabel("Number of Clusters (k)", fontsize=11)
    ax.set_ylabel("Silhouette Score", fontsize=11)
    ax.set_title("Silhouette Score vs. Number of Clusters (k=2 to 8)", fontsize=13)
    ax.legend(title="Distance Metric")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Silhouette sweep curves plot saved to: {out_path}")


def main():
    print("=" * 70)
    print("  Phase 5: Evaluation and Metric Comparison")
    print("=" * 70)

    raw_dir = PATHS["raw_data"]
    processed_dir = PATHS["processed_data"]
    models_dir = PATHS["models"]
    tables_dir = PATHS["tables"]
    figures_dir = PATHS["figures"]

    features_csv = processed_dir / "trip_features.csv"
    euc_path = models_dir / "dist_euclidean.npy"
    cos_path = models_dir / "dist_cosine.npy"
    dtw_path = models_dir / "dist_dtw.npy"
    assignments_csv = models_dir / "cluster_assignments_k3.csv"
    sweep_csv = models_dir / "cluster_sweep_results.csv"

    features_df = pd.read_csv(features_csv)
    dist_matrices = {
        "Euclidean": np.load(euc_path),
        "Cosine": np.load(cos_path),
        "DTW": np.load(dtw_path),
    }

    assignments_df = pd.read_csv(assignments_csv)
    cluster_k3 = {
        "Euclidean": assignments_df["cluster_euclidean"].to_numpy(),
        "Cosine": assignments_df["cluster_cosine"].to_numpy(),
        "DTW": assignments_df["cluster_dtw"].to_numpy(),
    }

    # Ground-truth label inspection
    print("Inspecting GeoLife labels.txt files for ground-truth transportation modes...")
    true_labels = find_ground_truth_labels(features_df, raw_dir)
    n_labeled = sum(1 for x in true_labels if x is not None)
    print(f"Matched {n_labeled} / {len(features_df)} trips with genuine transportation labels.")

    if n_labeled > 0:
        valid_modes = set(x for x in true_labels if x is not None)
        print(f"Ground-truth modes represented: {valid_modes}")
    else:
        print("Note: Selected subset users do not have overlapping labels.txt records.")
        print("Supervised metrics (ARI, NMI) will be honestly reported as 'N/A' (no fake labels created).")

    # 1. Evaluate baseline k = 3
    print("\nEvaluating clustering performance for k=3:")
    eval_k3_df = evaluate_distance_metrics(dist_matrices, cluster_k3, true_labels if n_labeled > 0 else None)
    print(eval_k3_df.to_string(index=False))

    out_k3_csv = tables_dir / "metric_comparison_k3.csv"
    eval_k3_df.to_csv(out_k3_csv, index=False)
    print(f"\nSaved k=3 evaluation table to: {out_k3_csv}")

    # 2. Evaluate cluster sweeps across k in [2..8]
    print("\nEvaluating cluster sweep (k=2 to 8):")
    sweep_df = pd.read_csv(sweep_csv)
    sweep_dict: dict[str, dict[int, np.ndarray]] = {"Euclidean": {}, "Cosine": {}, "DTW": {}}

    for (metric, k), grp in sweep_df.groupby(["metric", "k"]):
        sweep_dict[metric][k] = grp["cluster_id"].to_numpy()

    sweep_eval_df = evaluate_cluster_sweep(dist_matrices, sweep_dict, true_labels if n_labeled > 0 else None)
    print(sweep_eval_df.to_string(index=False))

    out_sweep_csv = tables_dir / "metric_comparison_sweep.csv"
    sweep_eval_df.to_csv(out_sweep_csv, index=False)
    print(f"\nSaved cluster sweep evaluation table to: {out_sweep_csv}")

    # 3. Generate Evaluation Charts
    plot_silhouette_comparison(eval_k3_df, figures_dir / "silhouette_score_comparison.png")
    plot_silhouette_sweep_curves(sweep_eval_df, figures_dir / "silhouette_sweep_curves.png")

    print("\n✓ Phase 5 completed successfully!")


if __name__ == "__main__":
    main()
