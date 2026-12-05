"""Meet the data: a first, honest look at one month of taxi trips, before any cleaning.

    just inspect              # January 2025 (the default)
    just inspect 2025-02      # another downloaded month

Prints the size, the columns, the missing values, the data-quality problems (how many
rows each one affects) and the trip durations. Nothing is changed or saved: this step
only looks. The notebook notebooks/01_meet_the_data.ipynb uses the same functions.
"""

from __future__ import annotations

import argparse
from datetime import datetime

import polars as pl

from taxi_trip_duration.config import DEFAULT_MONTH, SOURCE, trips_file

PICKUP = "tpep_pickup_datetime"
DROPOFF = "tpep_dropoff_datetime"
UNKNOWN_ZONES = [264, 265]  # "Unknown" and "Outside of NYC" in the zone table


def load_trips(month: str = DEFAULT_MONTH) -> pl.LazyFrame:
    """The raw trips of one month, lazily, plus the trip duration in minutes."""
    path = trips_file(month)
    if not path.exists():
        raise SystemExit(f"{path.name} not found. Download it first:  just data {month}")
    return pl.scan_parquet(path).with_columns(
        duration_min=(pl.col(DROPOFF) - pl.col(PICKUP)).dt.total_seconds() / 60
    )


def month_bounds(month: str) -> tuple[datetime, datetime]:
    """First instant of the month, and first instant of the next month."""
    start = datetime.strptime(month, "%Y-%m")
    end = datetime(start.year + start.month // 12, start.month % 12 + 1, 1)
    return start, end


def overview(trips: pl.LazyFrame) -> pl.DataFrame:
    """Rows, columns, and the first and last pickup."""
    stats = trips.select(
        pl.len().alias("rows"),
        pl.col(PICKUP).min().alias("first_pickup"),
        pl.col(PICKUP).max().alias("last_pickup"),
    ).collect()
    return stats.with_columns(columns=pl.lit(len(trips.collect_schema()) - 1))  # minus duration_min


def schema(trips: pl.LazyFrame) -> pl.DataFrame:
    """Each column of the file with its type."""
    cols = {k: v for k, v in trips.collect_schema().items() if k != "duration_min"}
    return pl.DataFrame({"column": list(cols), "type": [str(t.base_type()) for t in cols.values()]})


def missing_values(trips: pl.LazyFrame) -> pl.DataFrame:
    """Columns that have missing values: how many, and what share of the rows."""
    total = trips.select(pl.len()).collect().item()
    nulls = trips.drop("duration_min").null_count().collect()
    return (
        nulls.unpivot(variable_name="column", value_name="missing")
        .filter(pl.col("missing") > 0)
        .with_columns(percent=(100 * pl.col("missing") / total).round(3))
        .sort("missing", descending=True)
    )


def missing_together(trips: pl.LazyFrame, columns: list[str]) -> pl.DataFrame:
    """Rows missing ANY of these columns, and rows missing ALL of them at once."""
    nulls = [pl.col(c).is_null() for c in columns]
    return trips.select(
        any_missing=pl.any_horizontal(nulls).sum(),
        all_missing=pl.all_horizontal(nulls).sum(),
    ).collect()


def missing_by(trips: pl.LazyFrame, column: str, by: str) -> pl.DataFrame:
    """For each value of `by`: trips, trips missing `column`, and the share missing."""
    return (
        trips.group_by(by)
        .agg(trips=pl.len(), missing=pl.col(column).is_null().sum())
        .with_columns(percent=(100 * pl.col("missing") / pl.col("trips")).round(1))
        .sort(by)
        .collect()
    )


def quality_checks(month: str) -> dict[str, pl.Expr]:
    """Each data-quality problem, as an expression that is True for the rows it affects."""
    start, end = month_bounds(month)
    d = pl.col("duration_min")
    return {
        "pickup outside the month": ~pl.col(PICKUP).is_between(start, end, closed="left"),
        "drop-off at or before pickup": d <= 0,
        "duration under 1 minute": (d > 0) & (d < 1),
        "duration over 5 hours": d > 300,
        "distance zero": pl.col("trip_distance") == 0,
        "distance over 100 miles": pl.col("trip_distance") > 100,
        "fare zero or negative": pl.col("fare_amount") <= 0,
        "total amount negative": pl.col("total_amount") < 0,
        "passenger count missing": pl.col("passenger_count").is_null(),
        "passenger count zero": pl.col("passenger_count") == 0,
        "unknown pickup or drop-off zone": pl.col("PULocationID").is_in(UNKNOWN_ZONES)
        | pl.col("DOLocationID").is_in(UNKNOWN_ZONES),
    }


def quality_report(trips: pl.LazyFrame, month: str) -> pl.DataFrame:
    """How many rows each problem affects. A row can have several problems."""
    checks = {name: expr.fill_null(False) for name, expr in quality_checks(month).items()}
    counts = (
        trips.select(
            pl.len().alias("_total"),
            *[expr.sum().alias(name) for name, expr in checks.items()],
            pl.any_horizontal(*checks.values()).sum().alias("at least one problem"),
        )
        .collect()
        .row(0, named=True)
    )
    total = counts.pop("_total")
    return pl.DataFrame(
        {"problem": list(counts), "rows": list(counts.values())},
        schema={"problem": pl.String, "rows": pl.Int64},
    ).with_columns(percent=(100 * pl.col("rows") / total).round(3))


def duration_summary(trips: pl.LazyFrame) -> pl.DataFrame:
    """The trip duration in minutes, raw: minimum, percentiles, maximum."""
    d = pl.col("duration_min")
    stats = {
        "min": d.min(),
        "1%": d.quantile(0.01),
        "25%": d.quantile(0.25),
        "median": d.median(),
        "mean": d.mean(),
        "75%": d.quantile(0.75),
        "99%": d.quantile(0.99),
        "max": d.max(),
    }
    row = trips.select(**stats).collect().row(0)
    return pl.DataFrame({"statistic": list(stats), "minutes": [round(v, 1) for v in row]})


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--month", default=DEFAULT_MONTH, help="year and month, e.g. 2025-01")
    month = parser.parse_args().month

    trips = load_trips(month)
    sections = [
        (f"{SOURCE}, {month}", overview(trips)),
        ("Columns", schema(trips)),
        ("Missing values", missing_values(trips)),
        (
            "Data-quality problems (a row can have several)",
            quality_report(trips, month),
        ),
        ("Trip duration, raw (minutes)", duration_summary(trips)),
    ]
    with pl.Config(
        tbl_rows=-1,
        tbl_hide_dataframe_shape=True,
        thousands_separator=",",
        fmt_str_lengths=40,
    ):
        for title, table in sections:
            print(f"\n== {title} ==")
            print(table)


if __name__ == "__main__":
    main()
