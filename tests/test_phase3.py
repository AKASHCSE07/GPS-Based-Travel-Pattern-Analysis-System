"""
tests/test_phase3.py
====================
Unit tests for Phase 3: Euclidean, Cosine, and Dynamic Time Warping distance calculations.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.distance_metrics import (
    validate_distance_matrix,
    compute_euclidean_distance_matrix,
    compute_cosine_distance_matrix,
    dtw_trajectory_distance,
    compute_dtw_distance_matrix,
)


@pytest.fixture
def sample_features_df() -> pd.DataFrame:
    """Sample DataFrame with 5 distinct feature vectors."""
    np.random.seed(42)
    data = {
        "trip_id": [f"t_{i}" for i in range(5)],
        "total_distance_m": [1000.0, 2500.0, 5000.0, 12000.0, 450.0],
        "duration_s": [600.0, 1200.0, 2400.0, 3600.0, 300.0],
        "avg_speed_ms": [1.67, 2.08, 2.08, 3.33, 1.5],
        "num_points": [50, 120, 250, 600, 30],
        "num_stops": [1, 2, 4, 10, 0],
        "avg_stop_duration_s": [60.0, 90.0, 120.0, 150.0, 0.0],
        "total_stop_duration_s": [60.0, 180.0, 480.0, 1500.0, 0.0],
        "stops_per_hour": [6.0, 6.0, 6.0, 10.0, 0.0],
        "start_lat": [39.9, 39.91, 39.95, 40.0, 39.88],
        "start_lon": [116.4, 116.41, 116.38, 116.35, 116.42],
        "end_lat": [39.92, 39.93, 39.98, 40.05, 39.89],
        "end_lon": [116.42, 116.43, 116.40, 116.33, 116.43],
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_trajectories() -> np.ndarray:
    """3 sample trajectories each of shape (10, 2)."""
    t1 = np.column_stack([np.linspace(39.90, 39.95, 10), np.linspace(116.40, 116.45, 10)])
    # t2: Same route but traversed with non-linear pacing
    t2 = np.column_stack([np.linspace(39.90, 39.95, 10) ** 1.001, np.linspace(116.40, 116.45, 10)])
    # t3: Completely different route
    t3 = np.column_stack([np.linspace(40.10, 40.15, 10), np.linspace(116.10, 116.15, 10)])
    return np.array([t1, t2, t3])


class TestMatrixValidation:
    def test_valid_matrix_passes(self):
        M = np.array([[0.0, 1.5, 2.0], [1.5, 0.0, 3.0], [2.0, 3.0, 0.0]])
        assert validate_distance_matrix(M) is True

    def test_non_square_fails(self):
        M = np.zeros((3, 4))
        with pytest.raises(ValueError, match="must be square"):
            validate_distance_matrix(M)

    def test_negative_entry_fails(self):
        M = np.array([[0.0, -1.0], [-1.0, 0.0]])
        with pytest.raises(ValueError, match="negative"):
            validate_distance_matrix(M)

    def test_nonzero_diagonal_fails(self):
        M = np.array([[0.5, 1.0], [1.0, 0.0]])
        with pytest.raises(ValueError, match="diagonal"):
            validate_distance_matrix(M)

    def test_asymmetric_fails(self):
        M = np.array([[0.0, 1.0], [2.0, 0.0]])
        with pytest.raises(ValueError, match="symmetric"):
            validate_distance_matrix(M)


class TestEuclideanDistance:
    def test_properties(self, sample_features_df):
        D, _ = compute_euclidean_distance_matrix(sample_features_df)
        assert D.shape == (5, 5)
        assert validate_distance_matrix(D) is True

    def test_identical_vector_zero_distance(self):
        df = pd.DataFrame({
            "total_distance_m": [100.0, 100.0],
            "duration_s": [50.0, 50.0],
            "avg_speed_ms": [2.0, 2.0],
            "num_points": [10, 10],
            "num_stops": [0, 0],
            "avg_stop_duration_s": [0.0, 0.0],
            "total_stop_duration_s": [0.0, 0.0],
            "stops_per_hour": [0.0, 0.0],
            "start_lat": [39.9, 39.9],
            "start_lon": [116.4, 116.4],
            "end_lat": [39.91, 39.91],
            "end_lon": [116.41, 116.41],
        })
        D, _ = compute_euclidean_distance_matrix(df)
        assert D[0, 1] == pytest.approx(0.0, abs=1e-6)


class TestCosineDistance:
    def test_properties(self, sample_features_df):
        D, _ = compute_cosine_distance_matrix(sample_features_df)
        assert D.shape == (5, 5)
        assert validate_distance_matrix(D) is True
        assert np.all(D >= 0.0)
        assert np.all(D <= 2.0 + 1e-6)


class TestDynamicTimeWarping:
    def test_identical_trajectories_zero(self, sample_trajectories):
        t1 = sample_trajectories[0]
        d = dtw_trajectory_distance(t1, t1)
        assert d == pytest.approx(0.0, abs=1e-6)

    def test_warping_alignment_advantage(self, sample_trajectories):
        t1, t2, t3 = sample_trajectories[0], sample_trajectories[1], sample_trajectories[2]
        d_close = dtw_trajectory_distance(t1, t2)
        d_far = dtw_trajectory_distance(t1, t3)
        assert d_close < d_far

    def test_dtw_matrix_properties(self, sample_trajectories):
        D = compute_dtw_distance_matrix(sample_trajectories)
        assert D.shape == (3, 3)
        assert validate_distance_matrix(D) is True
