"""
src/config_loader.py
====================
Loads and exposes the central project configuration from config/settings.yaml.

Usage
-----
    from src.config_loader import cfg, PATHS

    raw_dir = PATHS["raw_data"]          # e.g. "data/raw"
    n_clust = cfg["clustering"]["n_clusters_default"]
"""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Locate settings.yaml relative to this file
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent          # src/
_PROJECT_ROOT = _THIS_DIR.parent                      # project root
_CONFIG_FILE = _PROJECT_ROOT / "config" / "settings.yaml"


def load_config(config_path: Path | str = _CONFIG_FILE) -> dict:
    """Load YAML configuration file and return as a plain Python dict."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            "Make sure config/settings.yaml exists in the project root."
        )
    with open(config_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return raw


def _resolve_paths(raw_paths: dict) -> dict:
    """Convert relative path strings to absolute Path objects."""
    return {k: _PROJECT_ROOT / v for k, v in raw_paths.items()}


# ---------------------------------------------------------------------------
# Public singletons — imported directly by other modules
# ---------------------------------------------------------------------------
cfg: dict = load_config()

# PATHS is a convenience dict of {name: absolute Path}
PATHS: dict[str, Path] = _resolve_paths(cfg["paths"])

# Configure logging level from settings
_log_level = cfg.get("logging", {}).get("level", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, _log_level, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
logger.debug("Configuration loaded from %s", _CONFIG_FILE)
