"""
tests/test_data_loader_full.py
==============================
Unit tests for data_loader full pipeline (listing, scanning, label loading).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import list_users, load_user_labels, scan_dataset, load_trajectories
from src.config_loader import PATHS


class TestDataLoaderExtended:
    def test_list_users(self):
        users = list_users(PATHS["raw_data"])
        assert isinstance(users, list)
        assert len(users) == 182
        assert "000" in users

    def test_scan_dataset(self):
        summary = scan_dataset(PATHS["raw_data"])
        assert summary["n_users"] == 182
        assert summary["n_traj_files"] >= 17000
        assert summary["n_labeled_users"] >= 60

    def test_load_user_labels_found_and_not_found(self):
        # User 000 doesn't have labels.txt
        ldf_none = load_user_labels(PATHS["raw_data"], "000")
        assert ldf_none is None

        # User 010 has labels.txt
        ldf_010 = load_user_labels(PATHS["raw_data"], "010")
        assert ldf_010 is not None
        assert not ldf_010.empty
        assert "mode" in ldf_010.columns
