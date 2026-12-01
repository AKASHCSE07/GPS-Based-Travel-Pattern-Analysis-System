"""
dashboard/components/map_view.py
================================
Renders a premium, high-impact town-level Folium map of GPS routes for RouteOps.

Key design enhancements:
- OpenStreetMap standard tile selection with high readability and zero API keys.
- High-contrast route strokes with crisp neon/vibrant hues.
- Enhanced pulse-style start (emerald green), end (crimson red), and stop (amber) markers.
- Auto-centers and zooms to selected town-level boundaries.
- Compact and responsive layout (occupies ~70% of viewport).
"""

from __future__ import annotations

import json
from typing import List, Optional

import folium
import numpy as np
import pandas as pd

# Professional SaaS Geospatial Route Palette
ROUTEOPS_PALETTE = [
    "#38BDF8",  # Sky Blue
    "#34D399",  # Emerald Green
    "#F43F5E",  # Rose Red
    "#FBBF24",  # Amber Gold
    "#A78BFA",  # Violet
    "#22D3EE",  # Cyan
    "#FB923C",  # Orange
    "#E879F9",  # Fuchsia
    "#4ADE80",  # Light Green
    "#818CF8",  # Indigo
    "#F472B6",  # Pink
    "#2DD4BF",  # Teal
    "#60A5FA",  # Blue
    "#C084FC",  # Purple
    "#F87171",  # Soft Red
    "#FCD34D",  # Warm Yellow
    "#93C5FD",  # Soft Blue
    "#6EE7B7",  # Mint
    "#FDA4AF",  # Coral
    "#A5F3FC",  # Aqua
]


def create_compact_route_map(
    features_df: pd.DataFrame,
    gps_df: pd.DataFrame,
    selected_trip_ids: List[str],
    color_by: str = "trip",
    tile_theme: str = "OpenStreetMap",
) -> folium.Map:
    """
    Build a modern Folium Map centered on selected real GPS trajectories.
    Uses official OpenStreetMap standard tiles (no API key required).
    """
    map_kwargs = {
        "tiles": "OpenStreetMap",
        "control_scale": True,
        "prefer_canvas": True,
    }

    if not selected_trip_ids or gps_df.empty:
        # Default fallback view on Beijing area
        return folium.Map(location=[39.9042, 116.4074], zoom_start=12, **map_kwargs)

    # Filter GPS points for selected trips
    subset_gps = gps_df[gps_df["trip_id"].isin(selected_trip_ids)].copy()
    if subset_gps.empty:
        return folium.Map(location=[39.9042, 116.4074], zoom_start=12, **map_kwargs)

    # Compute bounding box and center
    min_lat, max_lat = float(subset_gps["latitude"].min()), float(subset_gps["latitude"].max())
    min_lon, max_lon = float(subset_gps["longitude"].min()), float(subset_gps["longitude"].max())
    center_lat = (min_lat + max_lat) / 2.0
    center_lon = (min_lon + max_lon) / 2.0

    # Build Map with standard OSM tiles
    m = folium.Map(
        location=[center_lat, center_lon],
        **map_kwargs,
    )

    # Auto-fit bounds strictly to the compact town-level extent
    m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]], padding=(25, 25))

    # Color mapping
    unique_keys = selected_trip_ids
    if color_by == "cluster_dtw" and "cluster_dtw" in features_df.columns:
        unique_keys = sorted(features_df["cluster_dtw"].unique())
    elif color_by == "cluster_euclidean" and "cluster_euclidean" in features_df.columns:
        unique_keys = sorted(features_df["cluster_euclidean"].unique())
    elif color_by == "cluster_cosine" and "cluster_cosine" in features_df.columns:
        unique_keys = sorted(features_df["cluster_cosine"].unique())

    color_map = {k: ROUTEOPS_PALETTE[idx % len(ROUTEOPS_PALETTE)] for idx, k in enumerate(unique_keys)}

    for trip_id in selected_trip_ids:
        trip_pts = subset_gps[subset_gps["trip_id"] == trip_id].sort_values("timestamp")
        if len(trip_pts) < 2:
            continue

        feat_row = features_df[features_df["trip_id"] == trip_id]
        if feat_row.empty:
            continue
        feat = feat_row.iloc[0]

        # Determine route color
        if color_by.startswith("cluster_") and color_by in feat:
            color = color_map.get(feat[color_by], "#38BDF8")
        else:
            color = color_map.get(trip_id, "#38BDF8")

        # Coordinates as [[lat, lon], ...]
        coords = trip_pts[["latitude", "longitude"]].to_numpy().tolist()

        popup_html = f"""
        <div style="font-family: 'Inter', Arial, sans-serif; font-size: 12px; background: #151F32; color: #F8FAFC; padding: 12px; border-radius: 8px; border: 1px solid #263449; min-width: 200px;">
            <div style="font-size: 11px; color: #22D3EE; font-weight: 700; text-transform: uppercase; margin-bottom: 6px;">Trip Details</div>
            <div style="font-weight: 700; color: #F8FAFC; margin-bottom: 6px;">{trip_id[:20]}...</div>
            <div style="display: flex; justify-content: space-between; margin: 3px 0; color: #94A3B8;"><span>User:</span> <b style="color: #F8FAFC;">{feat['user_id']}</b></div>
            <div style="display: flex; justify-content: space-between; margin: 3px 0; color: #94A3B8;"><span>Distance:</span> <b style="color: #38BDF8;">{feat['total_distance_m'] / 1000.0:.2f} km</b></div>
            <div style="display: flex; justify-content: space-between; margin: 3px 0; color: #94A3B8;"><span>Duration:</span> <b style="color: #F8FAFC;">{feat['duration_s'] / 60.0:.1f} min</b></div>
            <div style="display: flex; justify-content: space-between; margin: 3px 0; color: #94A3B8;"><span>Avg Speed:</span> <b style="color: #F8FAFC;">{feat['avg_speed_ms'] * 3.6:.1f} km/h</b></div>
            <div style="display: flex; justify-content: space-between; margin: 3px 0; color: #94A3B8;"><span>Stops:</span> <b style="color: #FBBF24;">{feat['num_stops']}</b></div>
        </div>
        """

        # Trajectory Polyline with soft casing glow
        folium.PolyLine(
            locations=coords,
            color=color,
            weight=4,
            opacity=0.9,
            tooltip=f"Route: {trip_id}",
            popup=folium.Popup(popup_html, max_width=320),
        ).add_to(m)

        # Start Marker (Glowing Emerald Green)
        start_pt = coords[0]
        folium.CircleMarker(
            location=start_pt,
            radius=6,
            color="#10B981",
            weight=2,
            fill=True,
            fill_color="#34D399",
            fill_opacity=1.0,
            tooltip=f"Start: {trip_id[:16]}",
        ).add_to(m)

        # End Marker (Glowing Crimson Red)
        end_pt = coords[-1]
        folium.CircleMarker(
            location=end_pt,
            radius=6,
            color="#E11D48",
            weight=2,
            fill=True,
            fill_color="#F43F5E",
            fill_opacity=1.0,
            tooltip=f"End: {trip_id[:16]}",
        ).add_to(m)

        # Detected Stationary Stops (Amber Warning Markers)
        stops_raw = feat.get("stops_details", "[]")
        if isinstance(stops_raw, str):
            try:
                stops_list = json.loads(stops_raw)
            except Exception:
                stops_list = []
        elif isinstance(stops_raw, list):
            stops_list = stops_raw
        else:
            stops_list = []

        for stop in stops_list:
            stop_lat = stop.get("latitude")
            stop_lon = stop.get("longitude")
            stop_dur = stop.get("duration_s", 0.0)
            if stop_lat and stop_lon:
                folium.CircleMarker(
                    location=[stop_lat, stop_lon],
                    radius=4,
                    color="#D97706",
                    weight=1.5,
                    fill=True,
                    fill_color="#FBBF24",
                    fill_opacity=0.95,
                    tooltip=f"Stop: {stop_dur:.0f}s ({trip_id[:12]})",
                ).add_to(m)

    return m
