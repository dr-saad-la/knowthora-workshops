"""The baseline: the score any real model must beat.

    just baseline             # January 2025 (the default)
    just baseline 2025-02     # another cleaned month

Splits the clean month by time (train: the first three weeks, test: the rest) and scores
two simple predictions on the test trips:

  1. the same duration for every trip: the median of all training trips;
  2. the median duration of the same pickup → drop-off zone pair in training.
     A pair never seen in training falls back to its pickup zone, then to rule 1.

The score is the MAE: the average error in minutes. The result is saved to
results/baseline_<month>.json, so the models of Lecture 2 compare against it.
The notebook notebooks/04_baseline.ipynb uses the same functions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from taxi_trip_duration.config import DEFAULT_MONTH
from taxi_trip_duration.data import load_clean, split_date, time_split
from taxi_trip_duration.inspect_data import PICKUP

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"  # the project folder
PAIR = ["PULocationID", "DOLocationID"]


def mae(actual: pl.Expr, predicted: pl.Expr) -> pl.Expr:
    """Mean absolute error: on average, how many minutes off we are."""
    return (actual - predicted).abs().mean()


def fit_medians(train: pl.LazyFrame) -> dict[str, pl.DataFrame | float]:
    """Everything the baseline 'learns' from training: three levels of medians."""
    return {
        "overall": train.select(pl.col("duration_min").median()).collect().item(),
        "pickup": train.group_by("PULocationID")
        .agg(pickup_median=pl.col("duration_min").median())
        .collect(),
        "pair": train.group_by(PAIR).agg(pair_median=pl.col("duration_min").median()).collect(),
    }


def predict(test: pl.LazyFrame, medians: dict) -> pl.LazyFrame:
    """Adds both baseline predictions to the test trips, and where the second one came from."""
    return (
        test.join(medians["pair"].lazy(), on=PAIR, how="left")
        .join(medians["pickup"].lazy(), on="PULocationID", how="left")
        .with_columns(
            pred_overall=pl.lit(medians["overall"]),
            pred_pair=pl.coalesce("pair_median", "pickup_median", pl.lit(medians["overall"])),
            source=pl.when(pl.col("pair_median").is_not_null())
            .then(pl.lit("zone pair"))
            .when(pl.col("pickup_median").is_not_null())
            .then(pl.lit("pickup zone"))
            .otherwise(pl.lit("overall")),
        )
    )


def scores(predicted: pl.LazyFrame) -> pl.DataFrame:
    """MAE of each baseline on the test trips."""
    y = pl.col("duration_min")
    row = predicted.select(
        overall=mae(y, pl.col("pred_overall")),
        pair=mae(y, pl.col("pred_pair")),
    ).collect()
    return pl.DataFrame(
        {
            "model": ["same median for every trip", "median of the zone pair"],
            "mae_min": [round(row["overall"][0], 2), round(row["pair"][0], 2)],
        }
    )


def error_by_hour(predicted: pl.LazyFrame) -> pl.DataFrame:
    """MAE of the zone-pair baseline for each hour of the day: where does it go wrong?"""
    return (
        predicted.group_by(hour=pl.col(PICKUP).dt.hour())
        .agg(trips=pl.len(), mae_min=mae(pl.col("duration_min"), pl.col("pred_pair")).round(2))
        .sort("hour")
        .collect()
    )


def coverage(predicted: pl.LazyFrame) -> pl.DataFrame:
    """For how many test trips the zone-pair median was available."""
    return (
        predicted.group_by("source")
        .agg(trips=pl.len())
        .with_columns(percent=(100 * pl.col("trips") / pl.col("trips").sum()).round(2))
        .sort("trips", descending=True)
        .collect()
    )


def run(month: str) -> dict:
    trips = load_clean(month)
    train, test = time_split(trips, month)
    medians = fit_medians(train)
    predicted = predict(test, medians)
    return {
        "month": month,
        "test_from": split_date(month).date().isoformat(),
        "train_trips": train.select(pl.len()).collect().item(),
        "test_trips": test.select(pl.len()).collect().item(),
        "scores": scores(predicted),
        "coverage": coverage(predicted),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--month", default=DEFAULT_MONTH, help="year and month, e.g. 2025-01")
    month = parser.parse_args().month

    result = run(month)
    print(f"\nTrain: {result['train_trips']:,} trips before {result['test_from']}")
    print(f"Test:  {result['test_trips']:,} trips from {result['test_from']}")
    with pl.Config(tbl_hide_dataframe_shape=True, thousands_separator=",", fmt_str_lengths=40):
        print("\n== Where the zone-pair prediction came from ==")
        print(result["coverage"])
        print("\n== Baseline scores on the test trips (MAE, minutes) ==")
        print(result["scores"])

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"baseline_{month}.json"
    saved = {
        **result,
        "scores": result["scores"].to_dicts(),
        "coverage": result["coverage"].to_dicts(),
    }
    out.write_text(json.dumps(saved, indent=2) + "\n")
    best = result["scores"]["mae_min"].min()
    print(f"\nThe score to beat: {best} minutes.  Saved {out}")


if __name__ == "__main__":
    main()
