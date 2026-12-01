"""
src/preprocessing.py
====================
Cleans raw GPS trajectory data loaded by data_loader.py.

What this module does
---------------------
1. Remove rows with NaT timestamps.
2. Remove rows with invalid / out-of-range coordinates or altitude.
3. Remove exact duplicate GPS records (same trip, same timestamp).
4. Sort each trajectory chronologically.
5. Remove GPS "jumps": consecutive points that imply an unrealistic speed
   (default threshold: 300 m/s ≈ 1 080 km/h, configurable in settings.yaml).
6. Drop trajectories that are too short to be meaningful (< min_points).

All thresholds are read from config/settings.yaml so they can be changed
without touching the code.

Public API
----------
    clean_gps_dataframe(df)   → cleaned pd.DataFrame, same GPS_COLUMNS schema
    get_cleaning_report(raw,
                        cleaned) → dict summarising what was removed

Design notes
------------
* The input is a DataFrame produced by data_loader.load_trajectories().
* The original raw files are NEVER modified.
* We use the Haversine formula (from feature_extraction.haversine_m) to
  calculate consecutive-point distances before the feature-extraction step,
  avoiding circular imports by implementing a small inline version here.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
import pandas as pd

from src.config_loader import cfg

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config thresholds
# ---------------------------------------------------------------------------
_GPS_CFG = cfg["gps"]
LAT_MIN: float = _GPS_CFG["lat_min"]
LAT_MAX: float = _GPS_CFG["lat_max"]
LON_MIN: float = _GPS_CFG["lon_min"]
LON_MAX: float = _GPS_CFG["lon_max"]
ALT_MIN: float = _GPS_CFG["alt_min"]
ALT_MAX: float = _GPS_CFG["alt_max"]
MAX_SPEED_MS: float = _GPS_CFG["max_speed_ms"]  # metres per second
MIN_POINTS: int = _GPS_CFG["min_points"]


# ===========================================================================
# Internal helpers
# ===========================================================================

_EARTH_R = 6_371_000.0   # Earth radius in metres


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great-circle distance (metres) between two GPS points.

    This is a local copy to avoid a circular import with feature_extraction.
    The authoritative Haversine implementation lives in feature_extraction.py.
    """
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * _EARTH_R * math.asin(math.sqrt(a))


def _flag_speed_jumps(group: pd.DataFrame) -> pd.Series:
    """
    Return a boolean mask (True = keep) for one trajectory group.

    Strategy
    --------
    For each consecutive pair of points we compute implied speed.
    If speed > MAX_SPEED_MS we mark the *later* point as a jump.
    We iterate because removing a jump may fix the next point's speed.
    This keeps the algorithm O(n) per trajectory.
    """
    if len(group) < 2:
        return pd.Series(True, index=group.index)

    keep = np.ones(len(group), dtype=bool)
    lats = group["latitude"].to_numpy()
    lons = group["longitude"].to_numpy()
    times = pd.to_datetime(group["timestamp"]).to_numpy(dtype="datetime64[ns]")

    prev_valid_i = 0
    for i in range(1, len(group)):
        if not keep[prev_valid_i]:
            continue
        # Convert nanoseconds to float seconds
        dt_s = (times[i] - times[prev_valid_i]).astype("timedelta64[ns]").astype(float) / 1e9
        if dt_s <= 0:
            continue
        dist_m = _haversine_m(lats[prev_valid_i], lons[prev_valid_i],
                              lats[i], lons[i])
        speed = dist_m / dt_s
        if speed > MAX_SPEED_MS:
            keep[i] = False
            logger.debug(
                "Speed jump: %.1f m/s at index %d (trip %s)",
                speed, i, group["trip_id"].iloc[0]
            )
        else:
            prev_valid_i = i

    return pd.Series(keep, index=group.index)


# ===========================================================================
# Public API
# ===========================================================================

def clean_gps_dataframe(
    df: pd.DataFrame,
    min_points: Optional[int] = None,
    max_speed_ms: Optional[float] = None,
) -> pd.DataFrame:
    """
    Apply all GPS cleaning steps to a raw trajectory DataFrame.

    Parameters
    ----------
    df           : Raw DataFrame from data_loader (must have GPS_COLUMNS).
    min_points   : Override for minimum points per trajectory.
    max_speed_ms : Override for maximum allowed speed (m/s).

    Returns
    -------
    Cleaned pd.DataFrame with the same column schema.

    Steps applied (in order)
    ------------------------
    1. Drop rows with NaT timestamp.
    2. Drop rows with NaN latitude or longitude.
    3. Drop rows where lat / lon / alt is out of valid range.
    4. Drop exact duplicate rows within the same trip_id + timestamp.
    5. Sort chronologically per trajectory.
    6. Remove speed-jump outlier points.
    7. Drop short trajectories (< min_points GPS records).
    """
    if df.empty:
        return df.copy()

    _min_pts = min_points if min_points is not None else MIN_POINTS
    _max_spd = max_speed_ms if max_speed_ms is not None else MAX_SPEED_MS

    n_start = len(df)
    removed: dict[str, int] = {}

    # ------------------------------------------------------------------ Step 1
    mask_nat = df["timestamp"].isna()
    df = df[~mask_nat].copy()
    removed["nat_timestamps"] = int(mask_nat.sum())

    # ------------------------------------------------------------------ Step 2
    mask_null_coords = df["latitude"].isna() | df["longitude"].isna()
    df = df[~mask_null_coords].copy()
    removed["null_coordinates"] = int(mask_null_coords.sum())

    # ------------------------------------------------------------------ Step 3
    mask_bad_lat = (df["latitude"] < LAT_MIN) | (df["latitude"] > LAT_MAX)
    mask_bad_lon = (df["longitude"] < LON_MIN) | (df["longitude"] > LON_MAX)
    mask_bad_alt = (df["altitude"] < ALT_MIN) | (df["altitude"] > ALT_MAX)
    mask_bad_range = mask_bad_lat | mask_bad_lon | mask_bad_alt
    df = df[~mask_bad_range].copy()
    removed["out_of_range"] = int(mask_bad_range.sum())

    # ------------------------------------------------------------------ Step 4
    mask_dup = df.duplicated(subset=["trip_id", "timestamp"], keep="first")
    df = df[~mask_dup].copy()
    removed["duplicates"] = int(mask_dup.sum())

    # ------------------------------------------------------------------ Step 5
    df = df.sort_values(["trip_id", "timestamp"]).reset_index(drop=True)

    # ------------------------------------------------------------------ Step 6
    # Flag speed jumps per trajectory group
    jump_mask_parts = []
    for _, grp in df.groupby("trip_id", sort=False):
        jump_mask_parts.append(_flag_speed_jumps(grp))
    jump_mask = pd.concat(jump_mask_parts).sort_index() if jump_mask_parts else pd.Series(dtype=bool)

    n_speed_jumps = int((~jump_mask).to_numpy().sum()) if not jump_mask.empty else 0
    removed["speed_jumps"] = n_speed_jumps
    if not jump_mask.empty:
        df = df[jump_mask].copy()

    # ------------------------------------------------------------------ Step 7
    traj_counts = df.groupby("trip_id")["point_index"].count()
    valid_trips = traj_counts[traj_counts >= _min_pts].index
    n_before_short = len(df)
    df = df[df["trip_id"].isin(valid_trips)].copy()
    removed["short_trajectories_pts"] = n_before_short - len(df)

    n_end = len(df)
    removed["total_removed"] = n_start - n_end

    logger.info(
        "Cleaning: %d → %d rows | removed: %s",
        n_start, n_end, removed,
    )

    # Re-index point_index within each clean trajectory
    df["point_index"] = df.groupby("trip_id").cumcount()
    df = df.reset_index(drop=True)
    return df


def get_cleaning_report(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> dict:
    """
    Generate a human-readable summary comparing raw and cleaned data.

    Returns
    -------
    dict with keys: n_raw_points, n_clean_points, n_removed, pct_removed,
                    n_raw_trips, n_clean_trips, n_dropped_trips
    """
    n_raw = len(raw_df)
    n_clean = len(cleaned_df)
    n_removed = n_raw - n_clean

    raw_trips = raw_df["trip_id"].nunique() if not raw_df.empty else 0
    clean_trips = cleaned_df["trip_id"].nunique() if not cleaned_df.empty else 0

    return {
        "n_raw_points": n_raw,
        "n_clean_points": n_clean,
        "n_removed_points": n_removed,
        "pct_removed": round(100.0 * n_removed / max(n_raw, 1), 2),
        "n_raw_trips": raw_trips,
        "n_clean_trips": clean_trips,
        "n_dropped_trips": raw_trips - clean_trips,
    }
