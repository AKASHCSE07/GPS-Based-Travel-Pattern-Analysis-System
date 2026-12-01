"""
tests/test_phase4.py
====================
Unit tests for Phase 4: Agglomerative Hierarchical Clustering with precomputed distance matrices.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering import (
    fit_hierarchical_clustering,
    run_clustering_across_metrics,
    sweep_cluster_counts,
)


@pytest.fixture
def sample_block_distance_matrix() -> np.ndarray:
    """
    Synthetic 6x6 distance matrix with 2 clear clusters (indices 0..2 and 3..5).
    """
    D = np.zeros((6, 6), dtype=float)
    # Cluster 1 internal distances: ~0.1
    D[0:3, 0:3] = 0.1
    # Cluster 2 internal distances: ~0.2
    D[3:6, 3:6] = 0.2
    # Inter-cluster distances: ~5.0
    D[0:3, 3:6] = 5.0
    D[3:6, 0:3] = 5.0
    np.fill_diagonal(D, 0.0)
    return D


class TestHierarchicalClustering:
    def test_fit_hierarchical_clustering(self, sample_block_distance_matrix):
        labels, model = fit_hierarchical_clustering(sample_block_distance_matrix, n_clusters=2)
        assert len(labels) == 6
        assert len(set(labels)) == 2
        # Points in cluster 1 must share the same label
        assert labels[0] == labels[1] == labels[2]
        # Points in cluster 2 must share the same label
        assert labels[3] == labels[4] == labels[5]
        # And they must be different
        assert labels[0] != labels[3]

    def test_invalid_matrix_dimensions(self):
        D = np.zeros((4, 5))
        with pytest.raises(ValueError, match="square"):
            fit_hierarchical_clustering(D, n_clusters=2)

    def test_invalid_n_clusters(self, sample_block_distance_matrix):
        with pytest.raises(ValueError, match="n_clusters"):
            fit_hierarchical_clustering(sample_block_distance_matrix, n_clusters=10)
        with pytest.raises(ValueError, match="n_clusters"):
            fit_hierarchical_clustering(sample_block_distance_matrix, n_clusters=0)

    def test_run_across_metrics(self, sample_block_distance_matrix):
        matrices = {
            "Euclidean": sample_block_distance_matrix,
            "DTW": sample_block_distance_matrix * 1.5,
            "Cosine": sample_block_distance_matrix * 0.2,
        }
        res = run_clustering_across_metrics(matrices, n_clusters=2)
        assert set(res.keys()) == {"Euclidean", "DTW", "Cosine"}
        for metric, lbls in res.items():
            assert len(lbls) == 6
            assert len(set(lbls)) == 2

    def test_sweep_cluster_counts(self, sample_block_distance_matrix):
        sweep = sweep_cluster_counts(sample_block_distance_matrix, cluster_range=[2, 3, 4])
        assert set(sweep.keys()) == {2, 3, 4}
        for k, lbls in sweep.items():
            assert len(set(lbls)) == k
