"""Canonical project paths.

Every module resolves file locations through this module so that scripts can be
run from any working directory.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

# Phase 1 outputs
PRICES_RAW = RAW / "prices.parquet"
PRICES_CSV = RAW / "prices.csv"
DOWNLOAD_META = RAW / "download_metadata.json"
QUALITY_REPORT = TABLES / "phase1_data_quality.csv"

_OUTPUT_DIRS = (RAW, PROCESSED, REPORTS, FIGURES, TABLES)


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes to."""
    for directory in _OUTPUT_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
