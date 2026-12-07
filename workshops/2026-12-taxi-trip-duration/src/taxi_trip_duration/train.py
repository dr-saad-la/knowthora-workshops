"""Train the four models and compare them with the baseline.

    just train                       # January 2025, 500,000 training trips (the default)
    just train 2025-01 1000000       # another month, or a bigger sample

Same split as the baseline: the models learn from a random sample of the first three
weeks and are scored on EVERY trip of the last days. Saves the scores to
results/models_<month>.json, and the best model to models/best_<month>.joblib, with
everything the app needs to use it.
"""

from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import version

import joblib
import numpy as np
import polars as pl

from taxi_trip_duration.config import DEFAULT_MONTH, MODELS_DIR, RESULTS_DIR
from taxi_trip_duration.data import load_clean, time_split
from taxi_trip_duration.features import FEATURES, add_features, fit_distance_tables, to_xy
from taxi_trip_duration.models import FIT_PARAMS, MODELS, SEED

DEFAULT_SAMPLE = 500_000


def prepare(month: str, sample: int = DEFAULT_SAMPLE) -> dict:
    """The training sample, the full test set, and the distance tables, all with features."""
    train, test = time_split(load_clean(month), month)
    tables = fit_distance_tables(train)  # learned from ALL training trips, never from the test
    train_df = add_features(train, tables).collect()
    if sample and train_df.height > sample:
        train_df = train_df.sample(n=sample, seed=SEED)
    return {
        "month": month,
        "train_all": train,  # all training trips (lazy), as the baseline uses them
        "train": train_df,
        "test": add_features(test, tables).collect(),
        "tables": tables,
    }


def mae(y: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.abs(y - predicted).mean())


def fit_and_score(model, data: dict, columns: list[str], fit_params: dict | None = None) -> dict:
    """Fit on the training sample, score on the test set, and time both."""
    X_train, y_train = to_xy(data["train"], columns)
    X_test, y_test = to_xy(data["test"], columns)
    start = time.perf_counter()
    model.fit(X_train, y_train, **(fit_params or {}))
    fit_s = time.perf_counter() - start
    start = time.perf_counter()
    predicted = model.predict(X_test)
    predict_s = time.perf_counter() - start
    return {
        "model": model,
        "mae_min": round(mae(y_test, predicted), 2),
        "fit_s": round(fit_s, 1),
        "predict_s": round(predict_s, 1),
    }


def baseline_score(month: str) -> float | None:
    """The score to beat, saved by `just baseline`."""
    path = RESULTS_DIR / f"baseline_{month}.json"
    if not path.exists():
        return None
    return min(s["mae_min"] for s in json.loads(path.read_text())["scores"])


def compare(data: dict, names: list[str] | None = None) -> tuple[pl.DataFrame, dict]:
    """Train each model; return the results table and the fitted models."""
    rows, fitted = [], {}
    for name in names or list(MODELS):
        print(f"  training {name} ...", flush=True)
        result = fit_and_score(MODELS[name](), data, FEATURES, FIT_PARAMS.get(name))
        fitted[name] = result.pop("model")
        rows.append({"model": name, **result})
    return pl.DataFrame(rows).sort("mae_min"), fitted


def save_best(name: str, model, data: dict, score: float, stem: str = "best") -> str:
    """Save a model with everything needed to use it: features and distance tables.

    Written to models/<stem>_<month>.joblib: "best" for `just train`, "tuned" for `just tune`.
    """
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / f"{stem}_{data['month']}.joblib"
    joblib.dump(
        {
            "name": name,
            "model": model,
            "features": FEATURES,
            "tables": data["tables"],
            "month": data["month"],
            "mae_min": score,
            "train_trips": data["train"].height,
        },
        path,
        compress=3,
    )
    return str(path)

def versions() -> dict[str, str]:
    packages = ["polars", "scikit-learn", "xgboost", "lightgbm", "numpy"]
    return {p: version(p) for p in packages}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--month", default=DEFAULT_MONTH, help="year and month, e.g. 2025-01")
    parser.add_argument("--sample", type=int, default=DEFAULT_SAMPLE, help="training trips")
    args = parser.parse_args()

    data = prepare(args.month, args.sample)
    print(f"\nTrain: {data['train'].height:,} trips (random sample of the first three weeks)")
    print(f"Test:  {data['test'].height:,} trips (all of the last days)\n")
    table, fitted = compare(data)

    to_beat = baseline_score(args.month)
    if to_beat is not None:
        table = pl.concat(
            [
                table,
                pl.DataFrame(
                    {"model": ["baseline: zone-pair median"], "mae_min": [to_beat]},
                ),
            ],
            how="diagonal",
        ).sort("mae_min")
    with pl.Config(tbl_hide_dataframe_shape=True, fmt_str_lengths=40, tbl_rows=-1):
        print("\n== Test scores (MAE, minutes), best first ==")
        print(table)

    best = table.filter(pl.col("model").is_in(list(fitted)))[0]
    name, score = best["model"][0], best["mae_min"][0]
    if to_beat is not None:
        gain = 100 * (to_beat - score) / to_beat
        print(f"\nBest model: {name}, {score} min ({gain:.0f}% better than the baseline {to_beat})")
    path = save_best(name, fitted[name], data, score)
    print(f"Saved {path}  ({MODELS_DIR.joinpath(path).stat().st_size / 1e6:.1f} MB)")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"models_{args.month}.json"
    record = {
        "month": args.month,
        "train_trips": data["train"].height,
        "test_trips": data["test"].height,
        "features": FEATURES,
        "baseline_mae_min": to_beat,
        "scores": table.to_dicts(),
        "best": name,
        "versions": versions(),
    }
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
