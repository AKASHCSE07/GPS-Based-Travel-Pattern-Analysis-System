"""
scripts/phase1_explore.py
=========================
Phase 1 — Dataset Inspection and Loading

Run this script FIRST after placing the GeoLife dataset under data/raw/.

Usage
-----
    # From the project root:
    python scripts/phase1_explore.py

What it does
------------
1. Checks whether the dataset is present under data/raw/Data/.
2. Prints a full dataset summary (users, trajectories, labelled users).
3. Loads trajectories for a small subset of users (configurable below).
4. Applies basic GPS cleaning.
5. Saves the cleaned subset to data/processed/gps_subset.csv.
6. Generates dataset-statistics tables and saves them to results/tables/.
7. Generates sample route plots and saves them to results/figures/.

Adjust SAMPLE_USERS and MAX_TRAJ_PER_USER to control how much data is loaded.
"""

from __future__ import annotations

import sys
import math
import logging
from pathlib import Path

# ---------------------------------------------------------------------------
# Make sure project root is on sys.path so `from src.xxx import ...` works
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for scripts
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

from src.config_loader import cfg, PATHS
from src.data_loader import scan_dataset, list_users, load_trajectories, load_user_labels
from src.preprocessing import clean_gps_dataframe, get_cleaning_report

logger = logging.getLogger(__name__)

# ===========================================================================
# Configuration for this exploration run
# ===========================================================================
RAW_DIR = PATHS["raw_data"]
PROCESSED_DIR = PATHS["processed_data"]
FIGURES_DIR = PATHS["figures"]
TABLES_DIR = PATHS["tables"]

# How many users to load in the exploration (change as needed)
SAMPLE_USERS: list[str] | None = None   # None → auto-select first 5 users
MAX_TRAJ_PER_USER: int | None = 20      # None → all trajectories


# ===========================================================================
# Helper functions
# ===========================================================================

def check_dataset_present(raw_dir: Path) -> bool:
    """Check if GeoLife data folder exists and is non-empty."""
    data_root = raw_dir / "Data"
    if not data_root.exists() or not any(data_root.iterdir()):
        return False
    return True


def print_section(title: str) -> None:
    width = 70
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def print_dataset_summary(summary: dict) -> None:
    print_section("GeoLife Dataset Summary")
    print(f"  Users found          : {summary['n_users']}")
    print(f"  Total .plt files     : {summary['n_traj_files']}")
    print(f"  Users with labels    : {summary['n_labeled_users']}")
    if summary["users_with_labels"]:
        print(f"  Labelled user IDs    : {', '.join(summary['users_with_labels'][:10])}", end="")
        if len(summary["users_with_labels"]) > 10:
            print(f"  … (+{len(summary['users_with_labels'])-10} more)", end="")
        print()
    if summary["sample_file_sizes_kb"]:
        sizes = summary["sample_file_sizes_kb"]
        print(f"  Sample .plt sizes    : min={min(sizes):.1f} KB, "
              f"max={max(sizes):.1f} KB, "
              f"mean={sum(sizes)/len(sizes):.1f} KB")


def print_cleaning_report(report: dict) -> None:
    print_section("GPS Data Cleaning Report")
    print(f"  Raw GPS points       : {report['n_raw_points']:,}")
    print(f"  Cleaned GPS points   : {report['n_clean_points']:,}")
    print(f"  Points removed       : {report['n_removed_points']:,} ({report['pct_removed']}%)")
    print(f"  Raw trajectories     : {report['n_raw_trips']:,}")
    print(f"  Clean trajectories   : {report['n_clean_trips']:,}")
    print(f"  Trajectories dropped : {report['n_dropped_trips']:,}")


def print_dataframe_summary(df: pd.DataFrame) -> None:
    print_section("Loaded GPS DataFrame — Overview")
    print(df.dtypes.to_string())
    print(f"\n  Shape: {df.shape}")
    print(f"\n  Null values per column:")
    print(df.isnull().sum().to_string())
    print(f"\n  First 5 rows:")
    print(df.head().to_string(index=False))


def save_per_trip_stats(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """
    Compute and save basic per-trip statistics:
    duration, point count, lat/lon range.
    """
    stats = df.groupby("trip_id").agg(
        user_id=("user_id", "first"),
        n_points=("point_index", "count"),
        start_time=("timestamp", "min"),
        end_time=("timestamp", "max"),
        lat_min=("latitude", "min"),
        lat_max=("latitude", "max"),
        lon_min=("longitude", "min"),
        lon_max=("longitude", "max"),
        alt_mean=("altitude", "mean"),
    ).reset_index()

    stats["duration_min"] = (
        (stats["end_time"] - stats["start_time"]).dt.total_seconds() / 60
    ).round(2)

    out_path = out_dir / "trip_stats_phase1.csv"
    stats.to_csv(out_path, index=False)
    logger.info("Saved per-trip stats → %s", out_path)
    return stats


def plot_sample_routes(df: pd.DataFrame, out_dir: Path,
                       n_routes: int = 12) -> None:
    """
    Plot a grid of individual GPS routes (lat/lon paths).
    Uses a subset of trips to keep the figure compact.
    """
    trips = df["trip_id"].unique()[:n_routes]
    ncols = 4
    nrows = math.ceil(len(trips) / ncols)

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 3.5, nrows * 3),
                             squeeze=False)
    cmap = matplotlib.colormaps["tab20"].resampled(len(trips))

    for idx, trip_id in enumerate(trips):
        ax = axes[idx // ncols][idx % ncols]
        sub = df[df["trip_id"] == trip_id].sort_values("timestamp")
        ax.plot(sub["longitude"], sub["latitude"],
                color=cmap(idx), linewidth=0.8, alpha=0.8)
        ax.scatter(sub["longitude"].iloc[0], sub["latitude"].iloc[0],
                   color="green", s=25, zorder=5, label="Start")
        ax.scatter(sub["longitude"].iloc[-1], sub["latitude"].iloc[-1],
                   color="red", s=25, zorder=5, label="End")
        ax.set_title(f"{trip_id[:18]}\n({len(sub)} pts)", fontsize=7)
        ax.set_xlabel("Longitude", fontsize=6)
        ax.set_ylabel("Latitude", fontsize=6)
        ax.tick_params(labelsize=5)

    # Hide unused subplots
    for idx in range(len(trips), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    plt.suptitle("Sample GPS Routes — Phase 1 Exploration", fontsize=11, y=1.01)
    plt.tight_layout()
    out_path = out_dir / "sample_routes_phase1.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("Saved sample routes figure → %s", out_path)
    print(f"  Figure saved: {out_path}")


def plot_user_trajectory_counts(summary: dict, out_dir: Path) -> None:
    """Bar chart of trajectory counts per user (from scan, no data loaded)."""
    # We use the user list from the scan; actual counts need raw scan
    # Here we just show n_users is known — full per-user counts would need
    # iterating; we show a representative summary instead.
    users = summary["users"]
    n = min(len(users), 30)   # show at most 30 users for readability
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(range(n), [1] * n, color="steelblue", edgecolor="white")
    ax.set_xticks(range(n))
    ax.set_xticklabels(users[:n], rotation=90, fontsize=7)
    ax.set_xlabel("User ID")
    ax.set_title(f"Users with Trajectory Data (showing first {n} of {len(users)})")
    plt.tight_layout()
    out_path = out_dir / "user_overview_phase1.png"
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close()
    logger.info("Saved user overview figure → %s", out_path)
    print(f"  Figure saved: {out_path}")


def show_label_statistics(raw_dir: Path, users_with_labels: list[str]) -> None:
    """Load and display transportation-mode label statistics."""
    print_section("Transportation Mode Labels (available users)")
    if not users_with_labels:
        print("  No users have labels.txt — ARI/NMI evaluation will not be possible")
        print("  (this is expected; most GeoLife users do not have labels)")
        return

    all_labels: list[pd.DataFrame] = []
    for uid in users_with_labels[:10]:  # sample first 10 to keep output compact
        ldf = load_user_labels(raw_dir, uid)
        if ldf is not None:
            all_labels.append(ldf)

    if not all_labels:
        print("  Labels.txt found but could not be parsed.")
        return

    combined_labels = pd.concat(all_labels, ignore_index=True)
    mode_counts = combined_labels["mode"].value_counts()
    print(f"  Transport modes found across {len(users_with_labels)} labelled users:")
    for mode, count in mode_counts.items():
        print(f"    {mode:20s}: {count:5d} label intervals")
    print(f"\n  NOTE: These are time-interval labels, not direct trip labels.")
    print(f"  Phase 5 will join these to trajectories where intervals overlap.")


# ===========================================================================
# Main pipeline
# ===========================================================================

def main() -> None:
    import math   # used in plot_sample_routes — keep import local for clarity

    print_section("Phase 1 — Dataset Inspection and Loading")

    # Ensure output directories exist
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ (1)
    print(f"\n  Checking dataset at: {RAW_DIR}")
    if not check_dataset_present(RAW_DIR):
        print("\n" + "!" * 70)
        print("  DATASET NOT FOUND")
        print("!" * 70)
        print(f"""
  The GeoLife GPS Trajectories dataset was not found at:
      {RAW_DIR / 'Data'}

  How to download it:
  -------------------
  1. Visit the official Microsoft download page:
     https://www.microsoft.com/en-us/download/details.aspx?id=52367

  2. Download the file: GeoLifeGPSTrajectories1.3.zip  (~298 MB)

  3. Extract the ZIP file so that the folder structure is:
       {RAW_DIR}/Data/000/Trajectory/
       {RAW_DIR}/Data/001/Trajectory/
       ...
       {RAW_DIR}/Data/181/Trajectory/

  4. Re-run this script:
       python scripts/phase1_explore.py

  Important:
  ----------
  * Do NOT place files directly under data/raw/ — the 'Data' sub-folder
    must be present (it comes from the ZIP extraction).
  * Do NOT modify or delete any .plt files in data/raw/.
  * The raw data folder is listed in .gitignore so it will not be
    accidentally uploaded to GitHub.
""")
        sys.exit(0)

    print("  ✓ Dataset found.\n")

    # ------------------------------------------------------------------ (2)
    print("  Scanning dataset (no data loaded into memory yet)…")
    summary = scan_dataset(RAW_DIR)
    print_dataset_summary(summary)

    # ------------------------------------------------------------------ (3)
    # Choose which users to load
    all_users = summary["users"]
    if SAMPLE_USERS is not None:
        users_to_load = SAMPLE_USERS
    else:
        users_to_load = all_users[:5]   # default: first 5 users

    print(f"\n  Loading trajectories for users: {users_to_load}")
    print(f"  Max trajectories per user: {MAX_TRAJ_PER_USER or 'all'}")

    raw_df = load_trajectories(RAW_DIR, users_to_load, MAX_TRAJ_PER_USER)

    if raw_df.empty:
        print("  ERROR: No trajectory data loaded. Check dataset path.")
        sys.exit(1)

    # ------------------------------------------------------------------ (4)
    print_dataframe_summary(raw_df)

    # ------------------------------------------------------------------ (5)
    print_section("Applying GPS Data Cleaning")
    cleaned_df = clean_gps_dataframe(raw_df)
    report = get_cleaning_report(raw_df, cleaned_df)
    print_cleaning_report(report)

    # ------------------------------------------------------------------ (6)
    print_section("Saving Processed Data")
    out_csv = PROCESSED_DIR / "gps_subset.csv"
    cleaned_df.to_csv(out_csv, index=False)
    print(f"  Saved cleaned GPS data → {out_csv}")

    # Save per-trip statistics
    trip_stats = save_per_trip_stats(cleaned_df, TABLES_DIR)
    print(f"\n  Per-trip statistics (first 5 rows):")
    print(trip_stats.head().to_string(index=False))

    # ------------------------------------------------------------------ (7)
    print_section("Generating Figures")
    plot_sample_routes(cleaned_df, FIGURES_DIR)
    plot_user_trajectory_counts(summary, FIGURES_DIR)

    # ------------------------------------------------------------------ (8)
    show_label_statistics(RAW_DIR, summary["users_with_labels"])

    # ------------------------------------------------------------------ (9)
    print_section("Phase 1 Summary")
    print(f"  Total users in dataset      : {summary['n_users']}")
    print(f"  Total trajectory files      : {summary['n_traj_files']}")
    print(f"  Users with mode labels      : {summary['n_labeled_users']}")
    print(f"  Users loaded (sample)       : {len(users_to_load)}")
    print(f"  Trajectories after cleaning : {cleaned_df['trip_id'].nunique()}")
    print(f"  GPS points after cleaning   : {len(cleaned_df):,}")
    print(f"\n  Output files:")
    print(f"    {PROCESSED_DIR / 'gps_subset.csv'}")
    print(f"    {TABLES_DIR / 'trip_stats_phase1.csv'}")
    print(f"    {FIGURES_DIR / 'sample_routes_phase1.png'}")
    print(f"    {FIGURES_DIR / 'user_overview_phase1.png'}")
    print(f"\n  ✓ Phase 1 complete. Ready for Phase 2 (preprocessing & feature extraction).")


if __name__ == "__main__":
    main()
