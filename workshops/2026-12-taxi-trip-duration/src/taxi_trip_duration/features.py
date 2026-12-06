"""Features: turn what we explored into the inputs of the models.

Every feature must be known BEFORE the trip starts, because that's when the app predicts:
the pickup and drop-off zones, the time, and an ESTIMATED distance (the median distance of
the zone pair in the training weeks). The real `trip_distance` is measured by the meter at
the END of the trip: using it would be a mild form of leakage (see `LEAKY`).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from taxi_trip_duration.explore import AIRPORT_ZONES
from taxi_trip_duration.inspect_data import DROPOFF, PICKUP

TARGET = "duration_min"
PAIR = ["PULocationID", "DOLocationID"]

# The honest features, in the order the models receive them
CATEGORICAL = ["PULocationID", "DOLocationID", "hour", "weekday"]
NUMERIC = ["est_distance", "is_weekend", "is_airport"]
FEATURES = CATEGORICAL + NUMERIC

# Columns only known AFTER the trip: never features. Used in the leakage demo only.
LEAKY = {
    "real distance (meter, end of trip)": ["trip_distance"],
    "total amount paid (end of trip)": ["total_amount"],
    "pickup and drop-off times": ["pickup_minute", "dropoff_minute"],
}


def fit_distance_tables(train: pl.LazyFrame) -> dict[str, pl.DataFrame | float]:
    """Learn the estimated distance from the training trips: by pair, by pickup zone, overall."""
    miles = pl.col("trip_distance").median()
    return {
        "pair": train.group_by(PAIR).agg(pair_miles=miles).collect(),
        "pickup": train.group_by("PULocationID").agg(pickup_miles=miles).collect(),
        "overall": train.select(miles).collect().item(),
    }


def add_features(trips: pl.LazyFrame, tables: dict) -> pl.LazyFrame:
    """Add every feature column (honest and leaky) to the trips."""
    pu, do = pl.col("PULocationID"), pl.col("DOLocationID")
    airport_ids = list(AIRPORT_ZONES)
    month_start = pl.col(PICKUP).dt.truncate("1mo")
    return (
        trips.join(tables["pair"].lazy(), on=PAIR, how="left")
        .join(tables["pickup"].lazy(), on="PULocationID", how="left")
        .with_columns(
            est_distance=pl.coalesce("pair_miles", "pickup_miles", pl.lit(tables["overall"])),
            hour=pl.col(PICKUP).dt.hour().cast(pl.Int32),
            weekday=pl.col(PICKUP).dt.weekday().cast(pl.Int32),
            is_weekend=(pl.col(PICKUP).dt.weekday() >= 6).cast(pl.Int32),
            is_airport=(pu.is_in(airport_ids) | do.is_in(airport_ids)).cast(pl.Int32),
            # for the leakage demo: minutes since the start of the month
            pickup_minute=(pl.col(PICKUP) - month_start).dt.total_seconds() / 60,
            dropoff_minute=(pl.col(DROPOFF) - month_start).dt.total_seconds() / 60,
        )
        .drop("pair_miles", "pickup_miles")
    )


def to_xy(trips: pl.DataFrame, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """The feature matrix X and the target y, as the models expect them."""
    return trips.select(columns).to_numpy().astype(np.float64), trips[TARGET].to_numpy()


def features_for(pickup: int, dropoff: int, hour: int, weekday: int, tables: dict) -> np.ndarray:
    """The features of ONE trip, before it starts: what the app sends to the model."""
    pair = tables["pair"].filter(
        (pl.col("PULocationID") == pickup) & (pl.col("DOLocationID") == dropoff)
    )
    by_pickup = tables["pickup"].filter(pl.col("PULocationID") == pickup)
    if pair.height:
        distance = pair["pair_miles"][0]
    elif by_pickup.height:
        distance = by_pickup["pickup_miles"][0]
    else:
        distance = tables["overall"]
    airport = int(pickup in AIRPORT_ZONES or dropoff in AIRPORT_ZONES)
    row = {
        "PULocationID": pickup,
        "DOLocationID": dropoff,
        "hour": hour,
        "weekday": weekday,
        "est_distance": distance,
        "is_weekend": int(weekday >= 6),
        "is_airport": airport,
    }
    return np.array([[row[c] for c in FEATURES]], dtype=np.float64)
