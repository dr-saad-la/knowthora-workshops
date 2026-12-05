"""Explore the clean trips: what makes a trip long or short?

Each function returns a small table, ready to read or to chart. The notebook
notebooks/03_explore.ipynb uses them; each answer points to a feature for Lecture 2.
"""

from __future__ import annotations

import polars as pl

from taxi_trip_duration.inspect_data import PICKUP

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
AIRPORT_ZONES = {1: "Newark (EWR)", 132: "JFK", 138: "LaGuardia"}


def by_hour(trips: pl.LazyFrame) -> pl.DataFrame:
    """Trips and median duration for each hour of the day."""
    return (
        trips.group_by(hour=pl.col(PICKUP).dt.hour())
        .agg(trips=pl.len(), median_min=pl.col("duration_min").median().round(1))
        .sort("hour")
        .collect()
    )


def by_weekday(trips: pl.LazyFrame) -> pl.DataFrame:
    """Trips and median duration for each day of the week."""
    return (
        trips.group_by(weekday_num=pl.col(PICKUP).dt.weekday())
        .agg(trips=pl.len(), median_min=pl.col("duration_min").median().round(1))
        .sort("weekday_num")
        .with_columns(weekday=pl.col("weekday_num").replace_strict(dict(enumerate(WEEKDAYS, 1))))
        .select("weekday", "trips", "median_min")
        .collect()
    )


def by_hour_and_weekday(trips: pl.LazyFrame) -> pl.DataFrame:
    """Median duration for each hour of each day of the week: rush hours show up."""
    return (
        trips.group_by(weekday_num=pl.col(PICKUP).dt.weekday(), hour=pl.col(PICKUP).dt.hour())
        .agg(median_min=pl.col("duration_min").median().round(1))
        .with_columns(weekday=pl.col("weekday_num").replace_strict(dict(enumerate(WEEKDAYS, 1))))
        .sort("weekday_num", "hour")
        .collect()
    )


def top_pairs(trips: pl.LazyFrame, zones: pl.DataFrame, n: int = 15) -> pl.DataFrame:
    """The most frequent pickup → drop-off zone pairs, with their names and median duration."""
    names = zones.lazy().select(pl.col("LocationID"), pl.col("Zone"))
    return (
        trips.group_by("PULocationID", "DOLocationID")
        .agg(
            trips=pl.len(),
            median_min=pl.col("duration_min").median().round(1),
            median_miles=pl.col("trip_distance").median().round(2),
        )
        .sort("trips", descending=True)
        .head(n)
        .join(
            names.rename({"LocationID": "PULocationID", "Zone": "pickup"}),
            on="PULocationID",
            how="left",
        )
        .join(
            names.rename({"LocationID": "DOLocationID", "Zone": "dropoff"}),
            on="DOLocationID",
            how="left",
        )
        .select("pickup", "dropoff", "trips", "median_min", "median_miles")
        .sort("trips", descending=True)
        .collect()
    )


def by_borough(trips: pl.LazyFrame, zones: pl.DataFrame) -> pl.DataFrame:
    """Trips and median duration by pickup borough."""
    boroughs = zones.lazy().select(PULocationID=pl.col("LocationID"), borough=pl.col("Borough"))
    return (
        trips.join(boroughs, on="PULocationID", how="left")
        .group_by("borough")
        .agg(trips=pl.len(), median_min=pl.col("duration_min").median().round(1))
        .sort("trips", descending=True)
        .collect()
    )


def airport_trips(trips: pl.LazyFrame) -> pl.DataFrame:
    """Trips from or to each airport, against all the other trips."""
    pu, do = pl.col("PULocationID"), pl.col("DOLocationID")
    label = pl.lit("not an airport trip")
    for zone_id, name in AIRPORT_ZONES.items():
        label = pl.when((pu == zone_id) | (do == zone_id)).then(pl.lit(name)).otherwise(label)
    return (
        trips.group_by(airport=label)
        .agg(
            trips=pl.len(),
            median_min=pl.col("duration_min").median().round(1),
            median_miles=pl.col("trip_distance").median().round(2),
        )
        .sort("trips", descending=True)
        .collect()
    )


def distance_sample(trips: pl.LazyFrame, n: int = 5_000, seed: int = 42) -> pl.DataFrame:
    """A random sample of trips (distance, duration), small enough for a scatter plot."""
    points = trips.select("trip_distance", "duration_min").collect()
    return points.sample(n=min(n, points.height), seed=seed)
