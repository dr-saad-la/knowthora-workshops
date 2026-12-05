"""Clean one month of taxi trips for predicting the trip duration.

    just clean                # January 2025 (the default)
    just clean 2025-02        # another downloaded month

Applies the cleaning rules in order, prints how many trips each rule removes, and writes
the clean trips to <DATASET_DIR>/nyc-taxi/clean/trips_<month>.parquet.

Only the problems that matter for the duration are fixed. A missing passenger count, for
example, does not stop us from predicting how long a trip takes, so those trips are kept.
The notebook notebooks/02_clean_the_data.ipynb uses the same functions.
"""

from __future__ import annotations

import argparse
from itertools import pairwise

import polars as pl

from taxi_trip_duration.config import CLEAN_DIR, DEFAULT_MONTH, clean_file
from taxi_trip_duration.inspect_data import (
    DROPOFF,
    PICKUP,
    UNKNOWN_ZONES,
    duration_summary,
    load_trips,
    month_bounds,
)

# The decisions of the cleaning, in one place
MIN_MINUTES = 1  # shorter: cancelled trips or meter errors
MAX_MINUTES = 180  # longer than 3 hours: a meter left running, not a trip
MAX_MILES = 100  # further: a distance error
MAX_MPH = 80  # faster on average: impossible in New York, a distance or clock error

# The columns kept for the next steps. The drop-off time and the amounts are kept on
# purpose: Lecture 2 uses them to show what data leakage looks like.
KEEP = [
    PICKUP,
    DROPOFF,
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "fare_amount",
    "total_amount",
    "duration_min",
]


def rules(month: str) -> dict[str, pl.Expr]:
    """Each cleaning rule as the condition a trip must meet to be KEPT, in the order applied."""
    start, end = month_bounds(month)
    d = pl.col("duration_min")
    miles = pl.col("trip_distance")
    return {
        "pickup inside the month": pl.col(PICKUP).is_between(start, end, closed="left"),
        f"duration {MIN_MINUTES} min to {MAX_MINUTES // 60} h": d.is_between(
            MIN_MINUTES, MAX_MINUTES
        ),
        f"distance above 0, up to {MAX_MILES} miles": (miles > 0) & (miles <= MAX_MILES),
        f"average speed up to {MAX_MPH} mph": miles / (d / 60) <= MAX_MPH,
        "fare above 0": pl.col("fare_amount") > 0,
        "known pickup and drop-off zones": ~pl.col("PULocationID").is_in(UNKNOWN_ZONES)
        & ~pl.col("DOLocationID").is_in(UNKNOWN_ZONES),
    }


def cleaning_report(trips: pl.LazyFrame, month: str) -> pl.DataFrame:
    """The rules applied one after the other: trips removed by each, and trips remaining."""
    conditions = [expr.fill_null(False) for expr in rules(month).values()]
    remaining = (
        trips.select(
            pl.len().alias("raw data"),
            *[
                pl.all_horizontal(conditions[: i + 1]).sum().alias(name)
                for i, name in enumerate(rules(month))
            ],
        )
        .collect()
        .row(0)
    )
    total = remaining[0]
    steps = ["raw data", *rules(month)]
    removed = [0, *[before - after for before, after in pairwise(remaining)]]
    return pl.DataFrame(
        {"step": steps, "removed": removed, "remaining": list(remaining)},
        schema={"step": pl.String, "removed": pl.Int64, "remaining": pl.Int64},
    ).with_columns(kept_percent=(100 * pl.col("remaining") / total).round(2))


def clean_trips(trips: pl.LazyFrame, month: str) -> pl.LazyFrame:
    """The trips that pass every rule, with only the columns we need."""
    keep = pl.all_horizontal([expr.fill_null(False) for expr in rules(month).values()])
    return trips.filter(keep).select(KEEP).sort(PICKUP)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--month", default=DEFAULT_MONTH, help="year and month, e.g. 2025-01")
    month = parser.parse_args().month

    trips = load_trips(month)
    clean = clean_trips(trips, month)

    with pl.Config(
        tbl_rows=-1, tbl_hide_dataframe_shape=True, thousands_separator=",", fmt_str_lengths=50
    ):
        print("\n== Cleaning, one rule after the other ==")
        print(cleaning_report(trips, month))
        print("\n== Trip duration after cleaning (minutes) ==")
        print(duration_summary(clean))

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    out = clean_file(month)
    clean.sink_parquet(out)
    print(f"\nWrote {out}  ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
