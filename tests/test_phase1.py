"""
tests/test_phase1.py
====================
Unit tests for Phase 1: data loading, timestamp conversion, GPS validation.

Run with:
    pytest tests/test_phase1.py -v

These tests do NOT require the real GeoLife dataset.
They work with synthetic minimal .plt content to verify correctness.
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Ensure project root on sys.path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import _parse_plt_file, _build_trip_id, list_users
from src.preprocessing import (
    clean_gps_dataframe,
    get_cleaning_report,
    _haversine_m,
)
from src.config_loader import cfg


# ===========================================================================
# Fixtures
# ===========================================================================

VALID_PLT_CONTENT = """\
Geolife trajectory
WGS 84
Altitude is in Feet
Reserved 3
0,2,255,1
0
39.906631,116.385564,0,492,39745.1864583333,2008-10-23,04:28:30
39.906776,116.385770,0,495,39745.1872685185,2008-10-23,04:29:41
39.906910,116.385890,0,495,39745.1880787037,2008-10-23,04:30:52
39.907050,116.386010,0,496,39745.1888888889,2008-10-23,04:32:00
39.907200,116.386130,0,497,39745.1897000000,2008-10-23,04:33:10
39.907300,116.386250,0,497,39745.1905000000,2008-10-23,04:34:00
39.907400,116.386370,0,498,39745.1913000000,2008-10-23,04:34:50
39.907500,116.386490,0,498,39745.1921000000,2008-10-23,04:35:40
39.907600,116.386610,0,499,39745.1929000000,2008-10-23,04:36:30
39.907700,116.386730,0,499,39745.1937000000,2008-10-23,04:37:20
"""

BAD_COORDS_PLT_CONTENT = """\
Geolife trajectory
WGS 84
Altitude is in Feet
Reserved 3
0,2,255,1
0
999.0,116.385564,0,492,39745.1864583333,2008-10-23,04:28:30
39.906776,999.0,0,495,39745.1872685185,2008-10-23,04:29:41
39.906910,116.385890,0,495,39745.1880787037,2008-10-23,04:30:52
"""


def _write_plt(tmp_dir: Path, content: str, filename: str = "test.plt") -> Path:
    p = tmp_dir / filename
    p.write_text(content, encoding="utf-8")
    return p


# ===========================================================================
# Test: Haversine distance
# ===========================================================================

class TestHaversine:
    def test_same_point_is_zero(self):
        d = _haversine_m(39.9, 116.4, 39.9, 116.4)
        assert d == pytest.approx(0.0, abs=1e-6)

    def test_known_distance(self):
        # Distance between Beijing Tiananmen (39.9087, 116.3975)
        # and a point ~100m east — approximate check
        d = _haversine_m(39.9087, 116.3975, 39.9087, 116.3985)
        # ~88 m at this latitude
        assert 70 < d < 110, f"Unexpected distance: {d}"

    def test_symmetry(self):
        d1 = _haversine_m(39.9, 116.4, 40.0, 116.5)
        d2 = _haversine_m(40.0, 116.5, 39.9, 116.4)
        assert d1 == pytest.approx(d2, rel=1e-9)

    def test_equatorial_1_degree(self):
        # 1 degree of longitude at equator ≈ 111,195 m
        d = _haversine_m(0.0, 0.0, 0.0, 1.0)
        assert 111_000 < d < 111_500

    def test_polar_distance(self):
        # North Pole to equator (via same longitude) ≈ 10,007,543 m
        d = _haversine_m(90.0, 0.0, 0.0, 0.0)
        assert 9_900_000 < d < 10_100_000


# ===========================================================================
# Test: PLT file parsing
# ===========================================================================

class TestPltParsing:
    def test_valid_plt_returns_dataframe(self, tmp_path):
        p = _write_plt(tmp_path, VALID_PLT_CONTENT)
        df = _parse_plt_file(p, trip_id="trip_001", user_id="000", traj_index=0)
        assert df is not None
        assert not df.empty

    def test_valid_plt_column_schema(self, tmp_path):
        p = _write_plt(tmp_path, VALID_PLT_CONTENT)
        df = _parse_plt_file(p, trip_id="trip_001", user_id="000", traj_index=0)
        expected_cols = {"trip_id", "user_id", "traj_index", "point_index",
                         "latitude", "longitude", "altitude", "timestamp"}
        assert expected_cols.issubset(set(df.columns))

    def test_valid_plt_row_count(self, tmp_path):
        p = _write_plt(tmp_path, VALID_PLT_CONTENT)
        df = _parse_plt_file(p, trip_id="trip_001", user_id="000", traj_index=0)
        # VALID_PLT_CONTENT has 10 data rows
        assert len(df) == 10

    def test_timestamp_parsed_correctly(self, tmp_path):
        p = _write_plt(tmp_path, VALID_PLT_CONTENT)
        df = _parse_plt_file(p, trip_id="trip_001", user_id="000", traj_index=0)
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
        assert df["timestamp"].iloc[0] == pd.Timestamp("2008-10-23 04:28:30")

    def test_latitude_values_correct(self, tmp_path):
        p = _write_plt(tmp_path, VALID_PLT_CONTENT)
        df = _parse_plt_file(p, trip_id="trip_001", user_id="000", traj_index=0)
        assert df["latitude"].iloc[0] == pytest.approx(39.906631, abs=1e-6)

    def test_empty_file_returns_none(self, tmp_path):
        p = _write_plt(tmp_path, "Geolife trajectory\nWGS 84\n\n\n\n\n")
        df = _parse_plt_file(p, trip_id="trip_002", user_id="000", traj_index=0)
        # Empty data returns None or empty DataFrame
        assert df is None or (df is not None and df.empty)

    def test_trip_id_assigned(self, tmp_path):
        p = _write_plt(tmp_path, VALID_PLT_CONTENT)
        df = _parse_plt_file(p, trip_id="my_trip_xyz", user_id="001", traj_index=3)
        assert (df["trip_id"] == "my_trip_xyz").all()
        assert (df["user_id"] == "001").all()

    def test_build_trip_id_format(self):
        tid = _build_trip_id("005", 7, "20080823025304.plt")
        assert tid.startswith("u005_t0007_")
        assert "20080823025304" in tid


# ===========================================================================
# Test: GPS Cleaning
# ===========================================================================

class TestGpsCleaning:

    def _make_df(self, tmp_path, content=VALID_PLT_CONTENT) -> pd.DataFrame:
        p = _write_plt(tmp_path, content)
        return _parse_plt_file(p, "trip_001", "000", 0)

    def test_clean_valid_data_keeps_all(self, tmp_path):
        raw = self._make_df(tmp_path)
        cleaned = clean_gps_dataframe(raw, min_points=5)
        # All rows valid → nothing removed
        assert len(cleaned) == len(raw)

    def test_bad_latitude_removed(self, tmp_path):
        p = _write_plt(tmp_path, BAD_COORDS_PLT_CONTENT)
        raw = _parse_plt_file(p, "trip_002", "000", 0)
        cleaned = clean_gps_dataframe(raw, min_points=1)
        # Row 1: lat=999 (invalid), Row 2: lon=999 (invalid) → removed
        bad_lats = (cleaned["latitude"] > 90) | (cleaned["latitude"] < -90)
        assert not bad_lats.any(), "Invalid latitudes survived cleaning"

    def test_nat_timestamps_removed(self, tmp_path):
        raw = self._make_df(tmp_path)
        raw.loc[raw.index[0], "timestamp"] = pd.NaT
        cleaned = clean_gps_dataframe(raw, min_points=1)
        assert cleaned["timestamp"].isna().sum() == 0

    def test_duplicates_removed(self, tmp_path):
        raw = self._make_df(tmp_path)
        # Inject duplicate of first row
        dup = raw.iloc[[0]].copy()
        raw = pd.concat([raw, dup], ignore_index=True)
        cleaned = clean_gps_dataframe(raw, min_points=1)
        # Duplicate should be gone
        assert cleaned.duplicated(subset=["trip_id", "timestamp"]).sum() == 0

    def test_short_trajectory_dropped(self, tmp_path):
        raw = self._make_df(tmp_path)
        # Raise min_points above the 10 we have → trajectory dropped
        cleaned = clean_gps_dataframe(raw, min_points=100)
        assert cleaned.empty

    def test_cleaning_report_structure(self, tmp_path):
        raw = self._make_df(tmp_path)
        cleaned = clean_gps_dataframe(raw, min_points=5)
        report = get_cleaning_report(raw, cleaned)
        required_keys = {
            "n_raw_points", "n_clean_points", "n_removed_points",
            "pct_removed", "n_raw_trips", "n_clean_trips", "n_dropped_trips",
        }
        assert required_keys.issubset(report.keys())
        assert report["n_raw_points"] >= report["n_clean_points"]
        assert 0 <= report["pct_removed"] <= 100

    def test_speed_jump_removed(self, tmp_path):
        """Inject a point implying ~10 km/s — should be removed."""
        raw = self._make_df(tmp_path)
        # Replace 5th point with one far away 1 second later
        raw = raw.copy().reset_index(drop=True)
        raw.loc[5, "latitude"] = 55.0   # ~1700 km from 39.9
        raw.loc[5, "longitude"] = 116.3
        raw.loc[5, "timestamp"] = raw.loc[4, "timestamp"] + pd.Timedelta(seconds=1)
        cleaned = clean_gps_dataframe(raw, min_points=5)
        # The jump point should be removed
        assert 55.0 not in cleaned["latitude"].values

    def test_output_sorted_by_timestamp(self, tmp_path):
        raw = self._make_df(tmp_path)
        # Shuffle timestamp order
        raw = raw.sample(frac=1, random_state=42)
        cleaned = clean_gps_dataframe(raw, min_points=5)
        timestamps = cleaned["timestamp"].values
        assert all(timestamps[i] <= timestamps[i + 1]
                   for i in range(len(timestamps) - 1)), \
            "Output not sorted by timestamp"


# ===========================================================================
# Test: Configuration loading
# ===========================================================================

class TestConfig:
    def test_config_loads(self):
        from src.config_loader import cfg
        assert isinstance(cfg, dict)
        assert "paths" in cfg
        assert "geolife" in cfg
        assert "gps" in cfg
        assert "stops" in cfg

    def test_plt_header_lines(self):
        assert cfg["geolife"]["plt_header_lines"] == 6

    def test_max_speed_positive(self):
        assert cfg["gps"]["max_speed_ms"] > 0

    def test_min_points_positive(self):
        assert cfg["gps"]["min_points"] > 0

    def test_stop_radius_positive(self):
        assert cfg["stops"]["spatial_radius_m"] > 0
