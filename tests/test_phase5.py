"""
tests/test_phase5.py
====================
Unit tests for Phase 5: Evaluation metrics (Silhouette, ARI, NMI).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import (
    compute_silhouette_score,
    compute_supervised_metrics,
    evaluate_distance_metrics,
)


@pytest.fixture
def well_separated_clusters() -> tuple[np.ndarray, np.ndarray]:
    """2 clusters of 3 points each with very small intra-cluster distance and huge inter-cluster distance."""
    D = np.zeros((6, 6), dtype=float)
    D[0:3, 0:3] = 0.05
    D[3:6, 3:6] = 0.05
    D[0:3, 3:6] = 50.0
    D[3:6, 0:3] = 50.0
    np.fill_diagonal(D, 0.0)
    labels = np.array([0, 0, 0, 1, 1, 1])
    return D, labels


class TestEvaluationMetrics:
    def test_silhouette_high_for_separated_clusters(self, well_separated_clusters):
        D, labels = well_separated_clusters
        score = compute_silhouette_score(D, labels)
        assert score > 0.8, f"Expected high silhouette score, got {score}"

    def test_silhouette_single_cluster_returns_zero(self, well_separated_clusters):
        D, _ = well_separated_clusters
        single_label = np.zeros(6, dtype=int)
        score = compute_silhouette_score(D, single_label)
        assert score == 0.0

    def test_supervised_metrics_perfect_match(self):
        true_labels = np.array(["walk", "walk", "bus", "bus"])
        pred_labels = np.array([0, 0, 1, 1])
        ari, nmi = compute_supervised_metrics(true_labels, pred_labels)
        assert ari == pytest.approx(1.0, abs=1e-5)
        assert nmi == pytest.approx(1.0, abs=1e-5)

    def test_supervised_metrics_none_when_no_ground_truth(self):
        pred_labels = np.array([0, 1, 0, 1])
        ari, nmi = compute_supervised_metrics(None, pred_labels)
        assert ari is None
        assert nmi is None

    def test_evaluate_distance_metrics_table_structure(self, well_separated_clusters):
        D, labels = well_separated_clusters
        matrices = {"Euclidean": D, "DTW": D}
        assignments = {"Euclidean": labels, "DTW": labels}
        df = evaluate_distance_metrics(matrices, assignments, true_labels=None)

        expected_cols = {"Metric", "Number of Clusters", "Silhouette Score", "ARI", "NMI"}
        assert expected_cols.issubset(df.columns)
        assert len(df) == 2
        assert df["ARI"].iloc[0] == "N/A"
        assert df["Silhouette Score"].iloc[0] > 0.8
