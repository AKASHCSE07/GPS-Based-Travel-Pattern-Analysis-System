"""
tests/test_dashboard.py
======================
Unit tests for Streamlit dashboard helper components (data loading & map creation).
"""

from __future__ import annotations

import sys
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.app import load_all_data
from dashboard.components.map_view import create_compact_route_map


@pytest.fixture
def dummy_map_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    features = pd.DataFrame({
        "trip_id": ["t_1", "t_2"],
        "user_id": ["u1", "u2"],
        "total_distance_m": [5000.0, 3000.0],
        "duration_s": [600.0, 400.0],
        "avg_speed_ms": [8.3, 7.5],
        "num_stops": [1, 0],
        "cluster_dtw": [0, 1],
        "cluster_euclidean": [0, 0],
        "stops_details": ['[{"latitude": 39.91, "longitude": 116.41, "duration_s": 120}]', '[]'],
    })

    gps = pd.DataFrame({
        "trip_id": ["t_1", "t_1", "t_2", "t_2"],
        "latitude": [39.90, 39.92, 39.91, 39.93],
        "longitude": [116.40, 116.42, 116.41, 116.43],
        "timestamp": [
            pd.Timestamp("2026-01-01 10:00:00"),
            pd.Timestamp("2026-01-01 10:10:00"),
            pd.Timestamp("2026-01-01 11:00:00"),
            pd.Timestamp("2026-01-01 11:06:40"),
        ],
    })
    return features, gps


class TestDashboardComponents:
    def test_load_all_data_executes_without_error(self):
        features_df, gps_df, k3_eval_df, sweep_df, dist_matrices = load_all_data()
        assert isinstance(features_df, pd.DataFrame)
        assert isinstance(gps_df, pd.DataFrame)
        assert isinstance(dist_matrices, dict)
        assert "Euclidean" in dist_matrices
        assert "DTW" in dist_matrices
        assert "Cosine" in dist_matrices

    def test_create_compact_route_map(self, dummy_map_data):
        features, gps = dummy_map_data
        m = create_compact_route_map(
            features_df=features,
            gps_df=gps,
            selected_trip_ids=["t_1", "t_2"],
            color_by="trip",
        )
        assert isinstance(m, folium.Map)
        # Check that children exist in the map (polylines, markers)
        assert len(m._children) > 0
