"""Where the data lives, set in one place for every script of the workshop.

The datasets stay outside the project, in a "datasets" folder in your home directory:

    macOS    /Users/<you>/datasets
    Linux    /home/<you>/datasets
    Windows  C:\\Users\\<you>\\datasets

To use another folder, set the DATASET_DIR environment variable.

See the folders used on your machine:  just where
"""

from __future__ import annotations

import os
from pathlib import Path

DATASET_DIR = Path(os.environ.get("DATASET_DIR") or Path.home() / "datasets").expanduser()
TAXI_DIR = DATASET_DIR / "nyc-taxi"
RAW_DIR = TAXI_DIR / "raw"  # files exactly as downloaded from the TLC
CLEAN_DIR = TAXI_DIR / "clean"  # files written by `just clean`

SOURCE = "NYC Taxi & Limousine Commission (TLC), Yellow Taxi Trip Records"
SOURCE_URL = "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page"
BASE_URL = "https://d37ci6vzurychx.cloudfront.net"

DEFAULT_MONTH = "2025-01"

# Small outputs of the project live in the project folder (results are committed, models are not)
PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR = PROJECT_DIR / "models"

ZONES_FILE = RAW_DIR / "taxi_zone_lookup.csv"
ZONES_URL = f"{BASE_URL}/misc/taxi_zone_lookup.csv"


def trips_file(month: str) -> Path:
    """The local Parquet file of one month, e.g. '2025-01'."""
    return RAW_DIR / f"yellow_tripdata_{month}.parquet"


def clean_file(month: str) -> Path:
    """The cleaned trips of one month, written by `just clean`."""
    return CLEAN_DIR / f"trips_{month}.parquet"


def trips_url(month: str) -> str:
    """The TLC download link of one month, e.g. '2025-01'."""
    return f"{BASE_URL}/trip-data/yellow_tripdata_{month}.parquet"


if __name__ == "__main__":
    print(f"DATASET_DIR  {DATASET_DIR}")
    print(f"raw data     {RAW_DIR}")
    print(f"clean data   {CLEAN_DIR}")
    files = sorted(RAW_DIR.glob("*")) + sorted(CLEAN_DIR.glob("*"))
    for f in files:
        size = f.stat().st_size
        shown = f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{size / 1e3:.0f} KB"
        name = f"{f.parent.name}/{f.name}"
        print(f"  {name:<42} {shown:>10}")
    if not files:
        print("  (no data yet: run `just data`)")
