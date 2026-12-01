"""
src/data_loader.py
==================
Reliable pipeline for reading Microsoft GeoLife GPS Trajectory .plt files.

GeoLife .plt format
-------------------
Each trajectory file contains 6 header lines (always skip them), followed by
one GPS record per line:

    Latitude, Longitude, 0, Altitude, Days-since-1899, Date, Time

Example:
    39.906631,116.385564,0,492,39745.1864583333,2008-10-23,04:28:30

Key design decisions
--------------------
* We NEVER modify raw files.
* We build a unique trip_id from (user_id, trajectory_index).
* We read timestamps from the Date + Time columns (more reliable than
  the fractional-day Days-since-1899 column, which we keep as backup).
* Lazy loading: functions accept user lists / subsets so we never have
  to load the entire 182-user dataset at once.
* Labels (transportation mode, e.g. walk, bus, bike …) are read from
  labels.txt when present and joined to trajectories where possible.

Public API
----------
    scan_dataset(raw_dir)             → Dataset summary statistics
    list_users(raw_dir)               → Sorted list of user IDs (strings)
    load_user_trajectories(raw_dir,
                           user_id,
                           max_traj)  → pd.DataFrame of GPS points
    load_trajectories(raw_dir,
                      user_ids,
                      max_per_user)  → pd.DataFrame (all users combined)
    load_user_labels(raw_dir,
                     user_id)        → pd.DataFrame | None
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from src.config_loader import cfg, PATHS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants from configuration
# ---------------------------------------------------------------------------
_PLT_HEADER = cfg["geolife"]["plt_header_lines"]  # = 6
_PLT_COLS = cfg["geolife"]["plt_columns"]          # list of 7 column names
_LABELS_FILE = cfg["geolife"]["labels_file"]       # "labels.txt"

# Output column schema (what every downstream module expects)
GPS_COLUMNS = [
    "trip_id",
    "user_id",
    "traj_index",
    "point_index",
    "latitude",
    "longitude",
    "altitude",
    "timestamp",
]


# ===========================================================================
# Internal helpers
# ===========================================================================

def _parse_plt_file(filepath: Path, trip_id: str, user_id: str,
                    traj_index: int) -> Optional[pd.DataFrame]:
    """
    Parse a single .plt file and return a DataFrame.

    Parameters
    ----------
    filepath   : Full path to the .plt file.
    trip_id    : Unique identifier string for this trajectory.
    user_id    : Parent user string (e.g. "000").
    traj_index : Positional index of this trajectory within the user folder.

    Returns
    -------
    pd.DataFrame with GPS_COLUMNS, or None if the file is unreadable / empty.
    """
    try:
        df = pd.read_csv(
            filepath,
            skiprows=_PLT_HEADER,
            header=None,
            names=_PLT_COLS,
            dtype={
                "latitude": float,
                "longitude": float,
                "zero_field": float,
                "altitude": float,
                "days_since_1899": float,
                "date_str": str,
                "time_str": str,
            },
            on_bad_lines="skip",   # gracefully skip malformed rows
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read %s: %s", filepath, exc)
        return None

    if df.empty:
        logger.debug("Empty file skipped: %s", filepath)
        return None

    # Build timestamp from date_str + time_str
    # (more reliable than fractional days_since_1899)
    try:
        df["timestamp"] = pd.to_datetime(
            df["date_str"] + " " + df["time_str"],
            format="%Y-%m-%d %H:%M:%S",
            errors="coerce",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Timestamp parse failed for %s: %s", filepath, exc)
        df["timestamp"] = pd.NaT

    df["trip_id"] = trip_id
    df["user_id"] = user_id
    df["traj_index"] = traj_index
    df["point_index"] = range(len(df))

    # Drop helper columns we no longer need
    df = df.drop(columns=["zero_field", "date_str", "time_str",
                           "days_since_1899"], errors="ignore")

    return df[GPS_COLUMNS]


def _build_trip_id(user_id: str, traj_index: int, filename: str) -> str:
    """Build a human-readable trip identifier."""
    stem = Path(filename).stem  # e.g. "20080823025304"
    return f"u{user_id}_t{traj_index:04d}_{stem}"


# ===========================================================================
# Public API
# ===========================================================================

def list_users(raw_dir: Path | str = PATHS["raw_data"]) -> list[str]:
    """
    Return a sorted list of user-ID strings found in raw_dir/Data/.

    GeoLife stores user data under  <raw_dir>/Data/<user_id>/Trajectory/
    User IDs are zero-padded 3-digit strings: "000", "001", …, "181".
    """
    raw_dir = Path(raw_dir)
    data_root = raw_dir / "Data"
    if not data_root.exists():
        # Fallback: some extractions put folders directly under raw_dir
        data_root = raw_dir
    users = sorted(
        p.name for p in data_root.iterdir()
        if p.is_dir() and p.name.isdigit()
    )
    logger.info("Found %d user folders in %s", len(users), data_root)
    return users


def load_user_labels(raw_dir: Path | str,
                     user_id: str) -> Optional[pd.DataFrame]:
    """
    Load transportation-mode labels for a user from labels.txt (if present).

    GeoLife labels.txt format (tab-separated):
        Start Time              End Time                Transportation Mode
        2008/10/23 02:53:04     2008/10/23 11:11:12     walk

    Returns None if the file does not exist for this user.
    """
    raw_dir = Path(raw_dir)
    labels_path = raw_dir / "Data" / user_id / _LABELS_FILE
    if not labels_path.exists():
        # Fallback path
        labels_path = raw_dir / user_id / _LABELS_FILE
    if not labels_path.exists():
        return None

    try:
        ldf = pd.read_csv(
            labels_path,
            sep="\t",
            skiprows=1,       # first line is the column header
            names=["start_time", "end_time", "mode"],
            dtype=str,
        )
        ldf["start_time"] = pd.to_datetime(
            ldf["start_time"], format="%Y/%m/%d %H:%M:%S", errors="coerce"
        )
        ldf["end_time"] = pd.to_datetime(
            ldf["end_time"], format="%Y/%m/%d %H:%M:%S", errors="coerce"
        )
        ldf["user_id"] = user_id
        logger.debug("Loaded %d label rows for user %s", len(ldf), user_id)
        return ldf
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read labels for user %s: %s", user_id, exc)
        return None


def load_user_trajectories(
    raw_dir: Path | str,
    user_id: str,
    max_traj: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load all (or at most max_traj) .plt trajectories for one user.

    Parameters
    ----------
    raw_dir   : Root of the raw dataset (contains a 'Data' sub-folder).
    user_id   : Zero-padded user ID string, e.g. "000".
    max_traj  : Optional cap on how many trajectory files to read.

    Returns
    -------
    pd.DataFrame with GPS_COLUMNS, sorted by (traj_index, timestamp).
    Returns an empty DataFrame if no valid files are found.
    """
    raw_dir = Path(raw_dir)
    traj_dir = raw_dir / "Data" / user_id / "Trajectory"
    if not traj_dir.exists():
        traj_dir = raw_dir / user_id / "Trajectory"
    if not traj_dir.exists():
        logger.warning("Trajectory folder not found for user %s", user_id)
        return pd.DataFrame(columns=GPS_COLUMNS)

    plt_files = sorted(traj_dir.glob("*.plt"))
    if max_traj is not None:
        plt_files = plt_files[:max_traj]

    frames: list[pd.DataFrame] = []
    for idx, plt_path in enumerate(plt_files):
        trip_id = _build_trip_id(user_id, idx, plt_path.name)
        df = _parse_plt_file(plt_path, trip_id, user_id, idx)
        if df is not None and not df.empty:
            frames.append(df)

    if not frames:
        logger.warning("No valid trajectories found for user %s", user_id)
        return pd.DataFrame(columns=GPS_COLUMNS)

    result = pd.concat(frames, ignore_index=True)
    result = result.sort_values(["traj_index", "timestamp"]).reset_index(drop=True)
    logger.info(
        "User %s: loaded %d trajectories, %d GPS points",
        user_id, len(frames), len(result),
    )
    return result


def load_trajectories(
    raw_dir: Path | str = PATHS["raw_data"],
    user_ids: Optional[Iterable[str]] = None,
    max_per_user: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load trajectories for multiple users and return a single combined DataFrame.

    Parameters
    ----------
    raw_dir       : Root of the raw dataset.
    user_ids      : Iterable of user-ID strings. None = load all users.
    max_per_user  : Maximum trajectories to read per user. None = all.

    Returns
    -------
    pd.DataFrame with GPS_COLUMNS for all requested users.
    """
    raw_dir = Path(raw_dir)
    if user_ids is None:
        user_ids = list_users(raw_dir)
    else:
        user_ids = list(user_ids)

    frames: list[pd.DataFrame] = []
    for uid in user_ids:
        df = load_user_trajectories(raw_dir, uid, max_per_user)
        if not df.empty:
            frames.append(df)

    if not frames:
        logger.warning("No trajectory data loaded for any user.")
        return pd.DataFrame(columns=GPS_COLUMNS)

    combined = pd.concat(frames, ignore_index=True)
    logger.info(
        "Total loaded: %d GPS points across %d users",
        len(combined), len(frames),
    )
    return combined


def scan_dataset(raw_dir: Path | str = PATHS["raw_data"]) -> dict:
    """
    Quickly scan the dataset directory and return summary statistics
    WITHOUT loading all GPS points into memory.

    Returns a dict with:
        users            : list of user IDs
        n_users          : number of users
        n_traj_files     : total .plt files
        users_with_labels: users that have a labels.txt file
        n_labeled_users  : count of users with labels
        plt_file_sizes_kb: list of file sizes (KB) for a random sample
    """
    raw_dir = Path(raw_dir)
    users = list_users(raw_dir)
    n_traj = 0
    users_with_labels: list[str] = []
    file_sizes: list[float] = []

    for uid in users:
        traj_dir = raw_dir / "Data" / uid / "Trajectory"
        if not traj_dir.exists():
            traj_dir = raw_dir / uid / "Trajectory"
        plts = list(traj_dir.glob("*.plt")) if traj_dir.exists() else []
        n_traj += len(plts)
        # Collect sizes of first 3 files per user (to estimate range)
        for p in plts[:3]:
            file_sizes.append(p.stat().st_size / 1024)

        labels_path = raw_dir / "Data" / uid / _LABELS_FILE
        if not labels_path.exists():
            labels_path = raw_dir / uid / _LABELS_FILE
        if labels_path.exists():
            users_with_labels.append(uid)

    summary = {
        "users": users,
        "n_users": len(users),
        "n_traj_files": n_traj,
        "users_with_labels": users_with_labels,
        "n_labeled_users": len(users_with_labels),
        "sample_file_sizes_kb": file_sizes[:50],
    }

    logger.info(
        "Dataset scan: %d users, %d trajectory files, %d users with labels",
        summary["n_users"], summary["n_traj_files"], summary["n_labeled_users"],
    )
    return summary
