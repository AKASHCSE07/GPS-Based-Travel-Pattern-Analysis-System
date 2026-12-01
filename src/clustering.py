"""
src/clustering.py
=================
Implements Agglomerative Hierarchical Clustering for travel-pattern grouping.

Why Hierarchical Clustering?
-----------------------------
1. Works with precomputed arbitrary distance matrices (unlike K-Means, which requires Euclidean space).
2. Enables a direct, fair comparison between Euclidean, DTW, and Cosine distance matrices under the exact same clustering algorithm.
3. Linkage options:
   - 'average' (UPGMA): minimizes average pairwise distance between clusters (default, robust).
   - 'complete': prevents elongated chain clusters.
   - 'single': detects arbitrary shapes but prone to chaining.

Cluster assignments are purely unsupervised IDs (0, 1, 2, ...). No manual semantic labels
(such as 'business' or 'leisure') are assumed or hardcoded.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from src.config_loader import cfg

logger = logging.getLogger(__name__)

DEFAULT_N_CLUSTERS = int(cfg.get("clustering", {}).get("n_clusters_default", 3))
DEFAULT_LINKAGE = str(cfg.get("clustering", {}).get("linkage", "average"))


def fit_hierarchical_clustering(
    dist_matrix: np.ndarray,
    n_clusters: int = DEFAULT_N_CLUSTERS,
    linkage: str = DEFAULT_LINKAGE,
) -> Tuple[np.ndarray, AgglomerativeClustering]:
    """
    Fit Agglomerative Hierarchical Clustering on a precomputed distance matrix.

    Parameters:
    -----------
    dist_matrix : Square symmetric pairwise distance matrix (N x N).
    n_clusters  : Target number of clusters (k).
    linkage     : Linkage criterion ('average', 'complete', 'single').

    Returns:
    --------
    (cluster_labels, model_instance)
    """
    if dist_matrix.ndim != 2 or dist_matrix.shape[0] != dist_matrix.shape[1]:
        raise ValueError(f"Distance matrix must be square (N x N), got {dist_matrix.shape}")

    n_samples = dist_matrix.shape[0]
    if n_clusters < 1 or n_clusters > n_samples:
        raise ValueError(f"n_clusters must be between 1 and {n_samples}, got {n_clusters}")

    # Use metric='precomputed' to ingest custom distance matrices directly
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="precomputed",
        linkage=linkage,
    )
    labels = model.fit_predict(dist_matrix)
    return labels, model


def run_clustering_across_metrics(
    distance_matrices: Dict[str, np.ndarray],
    n_clusters: int = DEFAULT_N_CLUSTERS,
    linkage: str = DEFAULT_LINKAGE,
) -> Dict[str, np.ndarray]:
    """
    Run clustering separately across Euclidean, DTW, and Cosine distance matrices.

    Parameters:
    -----------
    distance_matrices: Dict mapping metric names to (N x N) distance matrices.
    n_clusters       : Number of clusters (k).
    linkage          : Linkage method.

    Returns:
    --------
    Dict mapping metric names to cluster label arrays of shape (N,).
    """
    results = {}
    for metric_name, dist_matrix in distance_matrices.items():
        labels, _ = fit_hierarchical_clustering(dist_matrix, n_clusters=n_clusters, linkage=linkage)
        results[metric_name] = labels
        logger.info(
            "Metric '%s' (k=%d): cluster counts = %s",
            metric_name, n_clusters, dict(pd.Series(labels).value_counts())
        )
    return results


def sweep_cluster_counts(
    dist_matrix: np.ndarray,
    cluster_range: List[int],
    linkage: str = DEFAULT_LINKAGE,
) -> Dict[int, np.ndarray]:
    """
    Run hierarchical clustering across a sweep of k values (e.g. k=2..8).
    """
    sweep_results = {}
    for k in cluster_range:
        labels, _ = fit_hierarchical_clustering(dist_matrix, n_clusters=k, linkage=linkage)
        sweep_results[k] = labels
    return sweep_results
