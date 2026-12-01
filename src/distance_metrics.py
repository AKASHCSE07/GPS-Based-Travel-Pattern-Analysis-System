"""
src/distance_metrics.py
=======================
Implements three distance metrics for comparing GPS travel patterns:

1. Euclidean Distance:
   - Evaluated on fixed-length scalar feature vectors (route, duration, stop features).
   - Features are standardized with StandardScaler to avoid dominance by large-magnitude variables.
   - Formula: d(x, y) = ||x - y||_2

2. Cosine Distance:
   - Evaluated on the standardized scalar feature vectors (with positive shift or normalized space).
   - Cosine Similarity: S_C(x, y) = (x . y) / (||x|| * ||y||)
   - Cosine Distance: d_cos(x, y) = 1 - S_C(x, y)
   - Handles zero vectors and clipping for numerical stability [0, 2].

3. Dynamic Time Warping (DTW):
   - Evaluated directly on the ordered sequence of spatial coordinates (N, 2).
   - Aligns trajectories of equal or variable duration / speed by warping time axis.
   - Cost matrix D(i, j) = dist(s1[i], s2[j]) + min(D[i-1, j], D[i, j-1], D[i-1, j-1])
   - Uses Haversine or Euclidean coordinate distance as the point-to-point ground distance.

Validation:
-----------
All distance matrix functions validate:
- Square matrix (N x N)
- Symmetric: D[i, j] == D[j, i]
- Zero diagonal: D[i, i] == 0
- Finite non-negative values: D[i, j] >= 0, no NaN or Inf
"""

from __future__ import annotations

import logging
import math
from typing import List, Tuple, Union

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.preprocessing import StandardScaler

from src.config_loader import cfg

logger = logging.getLogger(__name__)

# Feature fields configured for fixed-length vector comparison
DEFAULT_FEATURE_FIELDS = cfg.get("features", {}).get("fixed_vector_fields", [
    "total_distance_m",
    "duration_s",
    "avg_speed_ms",
    "num_points",
    "num_stops",
    "avg_stop_duration_s",
    "total_stop_duration_s",
    "stops_per_hour",
    "start_lat",
    "start_lon",
    "end_lat",
    "end_lon",
])


def validate_distance_matrix(matrix: np.ndarray, atol: float = 1e-5) -> bool:
    """
    Validate properties of a distance matrix:
    1. Square 2D array
    2. Finite non-negative entries
    3. Zero diagonal
    4. Symmetric
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Distance matrix must be square 2D array, got shape {matrix.shape}")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Distance matrix contains NaN or Inf values")

    if np.any(matrix < -atol):
        raise ValueError("Distance matrix contains negative distances")

    diag = np.diag(matrix)
    if not np.allclose(diag, 0.0, atol=atol):
        raise ValueError("Distance matrix diagonal entries must be zero")

    if not np.allclose(matrix, matrix.T, atol=atol):
        raise ValueError("Distance matrix is not symmetric")

    return True


def compute_euclidean_distance_matrix(
    features_df: pd.DataFrame,
    feature_cols: List[str] = DEFAULT_FEATURE_FIELDS,
    scaler: StandardScaler | None = None,
) -> Tuple[np.ndarray, StandardScaler]:
    """
    Compute pairwise Euclidean distance matrix across feature vectors.

    Parameters:
    -----------
    features_df : DataFrame containing the extracted features.
    feature_cols: List of numerical columns to include in the vector.
    scaler      : Optional pre-fitted StandardScaler.

    Returns:
    --------
    (distance_matrix, fitted_scaler)
    """
    # Select available columns
    available_cols = [c for c in feature_cols if c in features_df.columns]
    if not available_cols:
        raise ValueError(f"None of requested feature columns found in DataFrame: {feature_cols}")

    X = features_df[available_cols].to_numpy(dtype=float)

    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    # Compute pairwise Euclidean distance
    dist_condensed = pdist(X_scaled, metric="euclidean")
    dist_matrix = squareform(dist_condensed)

    # Enforce exact zero on diagonal and non-negativity
    np.fill_diagonal(dist_matrix, 0.0)
    dist_matrix = np.maximum(0.0, dist_matrix)
    validate_distance_matrix(dist_matrix)

    return dist_matrix, scaler


def compute_cosine_distance_matrix(
    features_df: pd.DataFrame,
    feature_cols: List[str] = DEFAULT_FEATURE_FIELDS,
    scaler: StandardScaler | None = None,
) -> Tuple[np.ndarray, StandardScaler]:
    """
    Compute pairwise Cosine distance matrix:
    d_cos(x, y) = 1 - (x . y) / (||x|| * ||y||)

    Parameters:
    -----------
    features_df : DataFrame containing the extracted features.
    feature_cols: List of numerical columns to include.
    scaler      : Optional pre-fitted StandardScaler.

    Returns:
    --------
    (distance_matrix, fitted_scaler)
    """
    available_cols = [c for c in feature_cols if c in features_df.columns]
    if not available_cols:
        raise ValueError(f"None of requested feature columns found in DataFrame: {feature_cols}")

    X = features_df[available_cols].to_numpy(dtype=float)

    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    # Safe cosine distance computation handling zero vectors
    dist_condensed = pdist(X_scaled, metric="cosine")
    # Replace potential NaN from identical zero vectors with 0.0
    dist_condensed = np.nan_to_num(dist_condensed, nan=0.0)
    dist_matrix = squareform(dist_condensed)

    np.fill_diagonal(dist_matrix, 0.0)
    dist_matrix = np.clip(dist_matrix, 0.0, 2.0)
    # Ensure exact symmetry
    dist_matrix = 0.5 * (dist_matrix + dist_matrix.T)
    np.fill_diagonal(dist_matrix, 0.0)
    validate_distance_matrix(dist_matrix)

    return dist_matrix, scaler


def dtw_trajectory_distance(
    seq1: np.ndarray,
    seq2: np.ndarray,
    point_metric: str = "euclidean",
) -> float:
    """
    Compute Dynamic Time Warping (DTW) distance between two coordinate trajectories.

    Parameters:
    -----------
    seq1, seq2: Arrays of shape (N, 2) and (M, 2) containing ordered (lat, lon) coordinates.
    point_metric: 'euclidean' for standard coordinate plane or 'haversine'.

    Returns:
    --------
    Warping path distance (float).
    """
    n, m = len(seq1), len(seq2)
    if n == 0 or m == 0:
        return 0.0

    # Local cost matrix
    if point_metric == "euclidean":
        cost_matrix = cdist(seq1, seq2, metric="euclidean")
    else:
        # Haversine distance
        from src.feature_extraction import haversine_m
        cost_matrix = np.zeros((n, m), dtype=float)
        for i in range(n):
            for j in range(m):
                cost_matrix[i, j] = haversine_m(seq1[i, 0], seq1[i, 1], seq2[j, 0], seq2[j, 1])

    # Accumulated cost matrix DP
    dtw = np.full((n + 1, m + 1), np.inf, dtype=float)
    dtw[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = cost_matrix[i - 1, j - 1]
            dtw[i, j] = cost + min(dtw[i - 1, j],    # insertion
                                   dtw[i, j - 1],    # deletion
                                   dtw[i - 1, j - 1]) # match

    return float(dtw[n, m])


def compute_dtw_distance_matrix(
    trajectories: Union[np.ndarray, List[np.ndarray]],
    point_metric: str = "euclidean",
) -> np.ndarray:
    """
    Compute pairwise DTW distance matrix across N trajectories.

    Parameters:
    -----------
    trajectories: Array of shape (N, T, 2) or list of N arrays each of shape (L_i, 2).
    point_metric: 'euclidean' or 'haversine'.

    Returns:
    --------
    (N, N) symmetric non-negative distance matrix.
    """
    n_trips = len(trajectories)
    dist_matrix = np.zeros((n_trips, n_trips), dtype=float)

    for i in range(n_trips):
        for j in range(i + 1, n_trips):
            d = dtw_trajectory_distance(trajectories[i], trajectories[j], point_metric=point_metric)
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d

    np.fill_diagonal(dist_matrix, 0.0)
    validate_distance_matrix(dist_matrix)
    return dist_matrix
