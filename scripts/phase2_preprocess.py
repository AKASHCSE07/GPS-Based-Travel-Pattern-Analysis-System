"""
scripts/phase2_preprocess.py
============================
Phase 2 — Preprocessing & Trip Feature Extraction

Reads cleaned GPS data (e.g. from data/processed/gps_subset.csv or runs
cleaning on user-specified subsets), extracts route, duration, and
stop-frequency features, and saves the final structured feature table.

Output:
-------
- data/processed/trip_features.csv (scalar features for tabular/ML analysis)
- data/processed/trip_trajectories_resampled.npy (resampled (N, 50, 2) coordinate arrays for DTW)
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config_loader import cfg, PATHS
from src.data_loader import load_trajectories
from src.preprocessing import clean_gps_dataframe, get_cleaning_report
from src.feature_extraction import extract_features_from_dataframe

logger = logging.getLogger(__name__)


def main():
    print("=" * 70)
    print("  Phase 2: Data Preprocessing and Feature Extraction")
    print("=" * 70)

    raw_dir = PATHS["raw_data"]
    processed_dir = PATHS["processed_data"]
    tables_dir = PATHS["tables"]

    gps_csv_path = processed_dir / "gps_subset.csv"
    if gps_csv_path.exists():
        print(f"Loading pre-cleaned GPS data from: {gps_csv_path}")
        gps_df = pd.read_csv(gps_csv_path)
        gps_df["timestamp"] = pd.to_datetime(gps_df["timestamp"])
    else:
        print("Pre-cleaned file not found. Loading users from raw dataset...")
        users = ["000", "001", "002", "003", "004"]
        raw_df = load_trajectories(raw_dir, user_ids=users, max_per_user=20)
        gps_df = clean_gps_dataframe(raw_df)
        gps_df.to_csv(gps_csv_path, index=False)
        print(f"Cleaned and saved to {gps_csv_path}")

    print(f"Total GPS records to process: {len(gps_df):,} across {gps_df['trip_id'].nunique()} trips")

    print("\nExtracting Route, Duration, and Stop-Frequency Features...")
    features_df = extract_features_from_dataframe(gps_df)

    # Separate array representations for DTW
    resampled_list = features_df["resampled_coords"].tolist()
    resampled_array = np.array(resampled_list, dtype=np.float32)  # shape (N, 50, 2)

    # Save resampled array for Phase 3 DTW computation
    npy_path = processed_dir / "trip_trajectories_resampled.npy"
    np.save(npy_path, resampled_array)
    print(f"Saved resampled coordinate tensor for DTW: {npy_path} (shape: {resampled_array.shape})")

    # Serialize stops_details to JSON string for tabular CSV compatibility
    features_df["stops_details"] = features_df["stops_details"].apply(json.dumps)
    # Drop raw resampled list from scalar tabular CSV
    tabular_features_df = features_df.drop(columns=["resampled_coords"])

    out_csv = processed_dir / "trip_features.csv"
    tabular_features_df.to_csv(out_csv, index=False)
    print(f"Saved extracted trip features table: {out_csv}")

    # Summary table
    print("\nFeature Extraction Summary:")
    print(tabular_features_df[[
        "trip_id", "total_distance_m", "duration_s", "avg_speed_ms", "num_stops", "stops_per_hour"
    ]].head(10).to_string())

    summary_stats = tabular_features_df.describe().round(2)
    summary_stats.to_csv(tables_dir / "feature_statistics.csv")
    print(f"\nSaved statistical summary to: {tables_dir / 'feature_statistics.csv'}")

    print("\n✓ Phase 2 completed successfully!")


if __name__ == "__main__":
    main()
