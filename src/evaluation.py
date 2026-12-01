"""
src/evaluation.py
=================
Implements cluster quality evaluation and distance metric comparison:

1. Silhouette Score (Unsupervised Metric):
   - Evaluates intra-cluster cohesion vs. inter-cluster separation.
   - Range: [-1, +1] where higher indicates superior cluster separation.
   - Evaluated directly on the corresponding precomputed distance matrix:
     s(i) = (b(i) - a(i)) / max(a(i), b(i))
   - Uses sklearn.metrics.silhouette_score with metric='precomputed'.

2. Adjusted Rand Index (ARI) (Supervised Metric):
   - Measures agreement between predicted clusters and true labels, adjusted for chance.
   - Range: [-1, +1] (0 = random assignment, 1 = identical clustering).
   - Only evaluated where genuine ground-truth labels exist.

3. Normalized Mutual Information (NMI) (Supervised Metric):
   - Measures mutual information between cluster assignments and ground truth, normalized [0, 1].
   - 0 = independent, 1 = complete agreement.

Handling of GeoLife Ground-Truth Labels:
----------------------------------------
- GeoLife does NOT have reliable trip-purpose labels (e.g. leisure vs. business vs. pilgrimage).
- GeoLife DOES have transportation mode labels (walk, bus, bike, car, taxi) for a subset of users
  (69 of 182 users) in labels.txt.
- If true labels are unavailable or unreliable for a given trip subset:
  ARI and NMI are reported as None / "N/A" (never fabricated or guessed).
- Silhouette Score serves as the primary rigorous unsupervised metric.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

logger = logging.getLogger(__name__)


def compute_silhouette_score(
    dist_matrix: np.ndarray,
    cluster_labels: np.ndarray,
) -> float:
    """
    Compute mean Silhouette Score using a precomputed distance matrix.

    Returns
    -------
    Silhouette score in [-1.0, 1.0].
    Returns 0.0 if number of unique clusters is <= 1 or equals number of samples.
    """
    unique_labels = np.unique(cluster_labels)
    n_clusters = len(unique_labels)
    n_samples = len(cluster_labels)

    if n_clusters <= 1 or n_clusters >= n_samples:
        logger.warning(
            "Silhouette score undefined for %d clusters with %d samples. Returning 0.0",
            n_clusters, n_samples
        )
        return 0.0

    score = silhouette_score(dist_matrix, cluster_labels, metric="precomputed")
    return float(score)


def compute_supervised_metrics(
    true_labels: Optional[Union[np.ndarray, List[Any]]],
    predicted_labels: np.ndarray,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Compute Adjusted Rand Index (ARI) and Normalized Mutual Information (NMI).

    Parameters:
    -----------
    true_labels     : Array of true labels, or None if ground truth unavailable.
    predicted_labels: Cluster assignment array.

    Returns:
    --------
    (ari_score, nmi_score) or (None, None) if true_labels is None or contains only NaNs.
    """
    if true_labels is None:
        return None, None

    true_arr = np.asarray(true_labels)
    # Check for empty or all-null ground truth
    valid_mask = pd.notna(true_arr)
    if not np.any(valid_mask) or len(np.unique(true_arr[valid_mask])) <= 1:
        return None, None

    # Calculate metrics only on valid labeled records
    sub_true = true_arr[valid_mask]
    sub_pred = predicted_labels[valid_mask]

    ari = float(adjusted_rand_score(sub_true, sub_pred))
    nmi = float(normalized_mutual_info_score(sub_true, sub_pred))
    return ari, nmi


def evaluate_distance_metrics(
    distance_matrices: Dict[str, np.ndarray],
    cluster_assignments: Dict[str, np.ndarray],
    true_labels: Optional[Union[np.ndarray, List[Any]]] = None,
) -> pd.DataFrame:
    """
    Evaluate multiple distance metrics for a fixed cluster count.

    Returns a DataFrame:
    Metric | Number of Clusters | Silhouette Score | ARI | NMI
    """
    records = []
    for metric_name, dist_matrix in distance_matrices.items():
        if metric_name not in cluster_assignments:
            continue
        labels = cluster_assignments[metric_name]
        k = len(np.unique(labels))

        sil = compute_silhouette_score(dist_matrix, labels)
        ari, nmi = compute_supervised_metrics(true_labels, labels)

        records.append({
            "Metric": metric_name,
            "Number of Clusters": k,
            "Silhouette Score": round(sil, 4),
            "ARI": round(ari, 4) if ari is not None else "N/A",
            "NMI": round(nmi, 4) if nmi is not None else "N/A",
        })

    return pd.DataFrame(records)


def evaluate_cluster_sweep(
    distance_matrices: Dict[str, np.ndarray],
    sweep_results: Dict[str, Dict[int, np.ndarray]],
    true_labels: Optional[Union[np.ndarray, List[Any]]] = None,
) -> pd.DataFrame:
    """
    Evaluate clustering metrics across multiple k values (sweep).
    """
    records = []
    for metric_name, dist_matrix in distance_matrices.items():
        k_dict = sweep_results.get(metric_name, {})
        for k, labels in sorted(k_dict.items()):
            sil = compute_silhouette_score(dist_matrix, labels)
            ari, nmi = compute_supervised_metrics(true_labels, labels)

            records.append({
                "Metric": metric_name,
                "Number of Clusters": k,
                "Silhouette Score": round(sil, 4),
                "ARI": round(ari, 4) if ari is not None else "N/A",
                "NMI": round(nmi, 4) if nmi is not None else "N/A",
            })

    return pd.DataFrame(records)
