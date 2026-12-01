"""
tests/test_phase2.py
====================
Unit tests for Phase 2: Feature extraction, stop detection, and trajectory resampling.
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

from src.feature_extraction import (
    haversine_m,
    detect_stops,
    resample_trajectory,
    extract_trip_features,
    extract_features_from_dataframe,
)


@pytest.fixture
def sample_moving_trip() -> pd.DataFrame:
    """A trip moving in a straight line at constant speed with 20 points, 10s intervals."""
    start_time = pd.Timestamp("2026-01-01 10:00:00")
    times = [start_time + pd.Timedelta(seconds=10 * i) for i in range(20)]
    lats = [39.9000 + 0.001 * i for i in range(20)]
    lons = [116.4000 + 0.001 * i for i in range(20)]

    return pd.DataFrame({
        "trip_id": "test_trip_moving",
        "user_id": "001",
        "point_index": list(range(20)),
        "latitude": lats,
        "longitude": lons,
        "altitude": [100.0] * 20,
        "timestamp": times,
    })


@pytest.fixture
def sample_trip_with_stop() -> pd.DataFrame:
    """A trip that moves, stays within 10 metres for 5 minutes, and then continues."""
    base_time = pd.Timestamp("2026-01-01 12:00:00")
    points = []
    
    # 5 points moving
    for i in range(5):
        points.append({
            "trip_id": "test_trip_stop",
            "user_id": "002",
            "point_index": len(points),
            "latitude": 39.9000 + 0.001 * i,
            "longitude": 116.4000,
            "altitude": 50.0,
            "timestamp": base_time + pd.Timedelta(seconds=10 * i),
        })

    # 10 points stationary (staying within ~2 meters for 300 seconds)
    stop_start_time = base_time + pd.Timedelta(seconds=50)
    for i in range(10):
        points.append({
            "trip_id": "test_trip_stop",
            "user_id": "002",
            "point_index": len(points),
            "latitude": 39.9050,
            "longitude": 116.4000,
            "altitude": 50.0,
            "timestamp": stop_start_time + pd.Timedelta(seconds=30 * i),
        })

    # 5 points moving away
    continue_time = stop_start_time + pd.Timedelta(seconds=330)
    for i in range(5):
        points.append({
            "trip_id": "test_trip_stop",
            "user_id": "002",
            "point_index": len(points),
            "latitude": 39.9050 + 0.001 * (i + 1),
            "longitude": 116.4000,
            "altitude": 50.0,
            "timestamp": continue_time + pd.Timedelta(seconds=10 * i),
        })

    return pd.DataFrame(points)


class TestHaversine:
    def test_haversine_accuracy(self):
        # Tiananmen to Olympic Park (~11.6 km north)
        d = haversine_m(39.9087, 116.3975, 40.0125, 116.3975)
        assert 11_000 < d < 12_000


class TestStopDetection:
    def test_detects_stationary_period(self, sample_trip_with_stop):
        lats = sample_trip_with_stop["latitude"].to_numpy()
        lons = sample_trip_with_stop["longitude"].to_numpy()
        times_ns = pd.to_datetime(sample_trip_with_stop["timestamp"]).to_numpy(dtype="datetime64[ns]").astype(np.int64)

        stops = detect_stops(lats, lons, times_ns, spatial_radius_m=50.0, min_stop_duration_s=60.0)
        assert len(stops) == 1
        assert stops[0]["duration_s"] >= 270.0

    def test_no_stop_for_moving_trip(self, sample_moving_trip):
        lats = sample_moving_trip["latitude"].to_numpy()
        lons = sample_moving_trip["longitude"].to_numpy()
        times_ns = pd.to_datetime(sample_moving_trip["timestamp"]).to_numpy(dtype="datetime64[ns]").astype(np.int64)

        stops = detect_stops(lats, lons, times_ns, spatial_radius_m=30.0, min_stop_duration_s=60.0)
        assert len(stops) == 0


class TestTrajectoryResampling:
    def test_resampled_length(self, sample_moving_trip):
        coords = sample_moving_trip[["latitude", "longitude"]].to_numpy()
        resampled = resample_trajectory(coords, target_length=50)
        assert resampled.shape == (50, 2)
        # Endpoints must remain preserved
        np.testing.assert_allclose(resampled[0], coords[0], atol=1e-5)
        np.testing.assert_allclose(resampled[-1], coords[-1], atol=1e-5)


class TestTripFeatureExtraction:
    def test_feature_keys(self, sample_trip_with_stop):
        feat = extract_trip_features(sample_trip_with_stop)
        expected_keys = {
            "trip_id", "user_id", "start_lat", "start_lon", "end_lat", "end_lon",
            "total_distance_m", "num_points", "start_time", "end_time", "duration_s",
            "avg_interval_s", "avg_speed_ms", "max_speed_ms", "num_stops",
            "avg_stop_duration_s", "total_stop_duration_s", "stops_per_hour",
            "resampled_coords", "stops_details"
        }
        assert expected_keys.issubset(feat.keys())
        assert feat["num_stops"] == 1
        assert feat["total_distance_m"] > 0
        assert feat["duration_s"] > 0

    def test_extract_dataframe(self, sample_moving_trip, sample_trip_with_stop):
        combined = pd.concat([sample_moving_trip, sample_trip_with_stop], ignore_index=True)
        feats_df = extract_features_from_dataframe(combined)
        assert len(feats_df) == 2
        assert "trip_id" in feats_df.columns
        assert set(feats_df["trip_id"]) == {"test_trip_moving", "test_trip_stop"}
