"""
src/feature_extraction.py
=========================
Extracts route, duration, and stop-frequency features from cleaned GPS trajectory data.

Features extracted per trip:
----------------------------
1. Route Features:
   - start_lat, start_lon: First coordinate of the trip.
   - end_lat, end_lon: Last coordinate of the trip.
   - total_distance_m: Great-circle distance along the trajectory using the Haversine formula.
   - num_points: Number of valid GPS records.
   - coordinate_sequence: Ordered list of (lat, lon) tuples.
   - resampled_sequence: Equidistantly sampled (lat, lon) trajectory for DTW comparison.

2. Duration Features:
   - start_time, end_time: Timestamp bounds of the trajectory.
   - duration_s: Elapsed trip time in seconds.
   - avg_interval_s: Average time gap between successive GPS records.
   - avg_speed_ms: total_distance_m / duration_s.
   - max_speed_ms: Maximum reliable instantaneous speed between points.

3. Stop-Frequency Features:
   - num_stops: Count of detected stationary events.
   - avg_stop_duration_s: Average duration of stops.
   - total_stop_duration_s: Cumulative stopped duration.
   - stops_per_hour: Rate of stops per hour of trip duration.

Stop Detection Method:
----------------------
A spatial-temporal density thresholding technique:
- A stop is initiated when consecutive points stay within a distance radius `spatial_radius_m`
  for at least `min_stop_duration_s`.
- If movement exceeds `spatial_radius_m`, the stop ends.
- Points separated by more than `max_gap_s` break continuity.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config_loader import cfg

logger = logging.getLogger(__name__)

EARTH_RADIUS_M = 6_371_000.0

# Load thresholds from configuration
_STOP_CFG = cfg.get("stops", {})
SPATIAL_RADIUS_M: float = float(_STOP_CFG.get("spatial_radius_m", 50.0))
MIN_STOP_DURATION_S: float = float(_STOP_CFG.get("min_stop_duration_s", 60.0))
MAX_GAP_S: float = float(_STOP_CFG.get("max_gap_s", 300.0))

DTW_SEQ_LEN: int = int(cfg.get("features", {}).get("dtw_sequence_length", 50))


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Compute great-circle distance in metres between two (lat, lon) points.
    """
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.asin(math.sqrt(max(0.0, min(1.0, a))))


def detect_stops(
    lats: np.ndarray,
    lons: np.ndarray,
    times_ns: np.ndarray,
    spatial_radius_m: float = SPATIAL_RADIUS_M,
    min_stop_duration_s: float = MIN_STOP_DURATION_S,
    max_gap_s: float = MAX_GAP_S,
) -> List[Dict[str, Any]]:
    """
    Detect stationary clusters (stops) in an ordered GPS sequence.

    Returns a list of dictionaries with stop details:
    [{'start_idx': i, 'end_idx': j, 'duration_s': dt, 'lat': mean_lat, 'lon': mean_lon}, ...]
    """
    n = len(lats)
    if n < 2:
        return []

    stops = []
    i = 0

    while i < n - 1:
        j = i + 1
        stop_found = False

        while j < n:
            dt_step_s = float(times_ns[j] - times_ns[j - 1]) / 1e9
            if dt_step_s > max_gap_s:
                # Gap too large to assume a continuous stop
                break

            # Distance from the anchor point i
            d = haversine_m(lats[i], lons[i], lats[j], lons[j])
            if d <= spatial_radius_m:
                # Still within spatial radius
                duration_s = float(times_ns[j] - times_ns[i]) / 1e9
                if duration_s >= min_stop_duration_s:
                    stop_found = True
                j += 1
            else:
                break

        if stop_found:
            end_idx = j - 1
            duration_s = float(times_ns[end_idx] - times_ns[i]) / 1e9
            mean_lat = float(np.mean(lats[i : end_idx + 1]))
            mean_lon = float(np.mean(lons[i : end_idx + 1]))
            stops.append({
                "start_idx": i,
                "end_idx": end_idx,
                "duration_s": duration_s,
                "latitude": mean_lat,
                "longitude": mean_lon,
            })
            i = end_idx + 1
        else:
            i += 1

    return stops


def resample_trajectory(coords: np.ndarray, target_length: int = DTW_SEQ_LEN) -> np.ndarray:
    """
    Resample a trajectory of shape (N, 2) to (target_length, 2) using linear arc-length interpolation.
    Preserves route geometry irrespective of sampling density.
    """
    n = len(coords)
    if n == target_length:
        return coords.copy()

    if n < 2:
        # Replicate point to target length
        return np.repeat(coords, target_length, axis=0)

    # Calculate cumulative distance along trajectory
    dists = [0.0]
    for i in range(1, n):
        d = haversine_m(coords[i - 1, 0], coords[i - 1, 1], coords[i, 0], coords[i, 1])
        dists.append(dists[-1] + d)

    total_dist = dists[-1]
    if total_dist <= 1e-6:
        # Virtually stationary
        return np.repeat(coords[:1], target_length, axis=0)

    cum_dist = np.array(dists)
    target_dists = np.linspace(0.0, total_dist, target_length)

    resampled_lats = np.interp(target_dists, cum_dist, coords[:, 0])
    resampled_lons = np.interp(target_dists, cum_dist, coords[:, 1])

    return np.column_stack([resampled_lats, resampled_lons])


def extract_trip_features(trip_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Extract route, duration, and stop-frequency features for a single trip.
    """
    trip_df = trip_df.sort_values("timestamp").reset_index(drop=True)
    trip_id = trip_df["trip_id"].iloc[0]
    user_id = trip_df["user_id"].iloc[0]

    lats = trip_df["latitude"].to_numpy(dtype=float)
    lons = trip_df["longitude"].to_numpy(dtype=float)
    times = pd.to_datetime(trip_df["timestamp"]).to_numpy(dtype="datetime64[ns]")
    times_ns = times.astype(np.int64)

    n_points = len(lats)
    start_time = pd.Timestamp(times[0])
    end_time = pd.Timestamp(times[-1])
    duration_s = max(0.0, float(times_ns[-1] - times_ns[0]) / 1e9)

    # Route Distance & Speed calculation
    step_distances = []
    step_speeds = []
    for i in range(1, n_points):
        d = haversine_m(lats[i - 1], lons[i - 1], lats[i], lons[i])
        dt = float(times_ns[i] - times_ns[i - 1]) / 1e9
        step_distances.append(d)
        if dt > 0:
            step_speeds.append(d / dt)

    total_distance_m = sum(step_distances)
    avg_interval_s = float(np.mean([float(times_ns[i] - times_ns[i - 1]) / 1e9 for i in range(1, n_points)])) if n_points > 1 else 0.0
    avg_speed_ms = total_distance_m / duration_s if duration_s > 0 else 0.0
    max_speed_ms = max(step_speeds) if step_speeds else 0.0

    # Stop Detection
    stops = detect_stops(lats, lons, times_ns)
    num_stops = len(stops)
    total_stop_duration_s = sum(s["duration_s"] for s in stops)
    avg_stop_duration_s = total_stop_duration_s / num_stops if num_stops > 0 else 0.0
    hours = duration_s / 3600.0
    stops_per_hour = num_stops / hours if hours > 0 else 0.0

    # Resampled trajectory for DTW sequence representation
    coords = np.column_stack([lats, lons])
    resampled = resample_trajectory(coords, DTW_SEQ_LEN)

    return {
        "trip_id": trip_id,
        "user_id": user_id,
        # Route features
        "start_lat": lats[0],
        "start_lon": lons[0],
        "end_lat": lats[-1],
        "end_lon": lons[-1],
        "total_distance_m": round(total_distance_m, 2),
        "num_points": n_points,
        # Duration features
        "start_time": start_time,
        "end_time": end_time,
        "duration_s": round(duration_s, 2),
        "avg_interval_s": round(avg_interval_s, 2),
        "avg_speed_ms": round(avg_speed_ms, 3),
        "max_speed_ms": round(max_speed_ms, 3),
        # Stop features
        "num_stops": num_stops,
        "avg_stop_duration_s": round(avg_stop_duration_s, 2),
        "total_stop_duration_s": round(total_stop_duration_s, 2),
        "stops_per_hour": round(stops_per_hour, 3),
        # Serialized representations
        "resampled_coords": resampled.tolist(),
        "stops_details": stops,
    }


def extract_features_from_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract features for all trips present in a GPS trajectory DataFrame.
    """
    features_list = []
    for _, trip_data in df.groupby("trip_id"):
        features_list.append(extract_trip_features(trip_data))

    return pd.DataFrame(features_list)
