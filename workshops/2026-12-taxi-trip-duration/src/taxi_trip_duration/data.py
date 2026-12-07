"""Load the clean trips and the zone names, and split the month by time.

Used by every step after `just clean`: exploration, the baseline, and the models.
"""

from __future__ import annotations

from datetime import datetime

import polars as pl

from taxi_trip_duration.config import ZONES_FILE, clean_file
from taxi_trip_duration.inspect_data import PICKUP, month_bounds

# Train on the first three weeks of the month, test on the rest: the model only ever
# sees the past, exactly as it will in real use.
TEST_FROM_DAY = 22

# For tuning only: the training weeks are split once more. Each setting learns from the
# first two weeks and is compared on the third. The test days are never used to choose.
VALID_FROM_DAY = 15

def load_clean(month: str) -> pl.LazyFrame:
    """The clean trips of one month, written by `just clean`."""
    path = clean_file(month)
    if not path.exists():
        raise SystemExit(f"{path.name} not found. Clean the month first:  just clean {month}")
    return pl.scan_parquet(path)


def load_zones() -> pl.DataFrame:
    """The 265 taxi zones: id, borough and name."""
    if not ZONES_FILE.exists():
        raise SystemExit(f"{ZONES_FILE.name} not found. Download it first:  just data")
    return pl.read_csv(ZONES_FILE).select(pl.col("LocationID").cast(pl.Int32), "Borough", "Zone")


def split_date(month: str) -> datetime:
    """The first instant of the test period."""
    start, _ = month_bounds(month)
    return start.replace(day=TEST_FROM_DAY)


def time_split(trips: pl.LazyFrame, month: str) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Train: pickups before the split date. Test: pickups from the split date on."""
    cut = split_date(month)
    return trips.filter(pl.col(PICKUP) < cut), trips.filter(pl.col(PICKUP) >= cut)


def validation_split(train: pl.LazyFrame, month: str) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Split the TRAINING trips: fit before the validation date, validate from it on."""
    start, _ = month_bounds(month)
    cut = start.replace(day=VALID_FROM_DAY)
    return train.filter(pl.col(PICKUP) < cut), train.filter(pl.col(PICKUP) >= cut)