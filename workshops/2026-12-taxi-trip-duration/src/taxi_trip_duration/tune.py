"""Tune LightGBM a little, without ever looking at the test days.

    just tune                      # January 2025, 500,000 training trips
    just tune 2025-01 1000000      # another month, or a bigger sample

1. Split the training weeks again: fit on 1–14 January, validate on 15–21 January.
2. For each candidate setting: learn on the fit part, with EARLY STOPPING on the validation
   part (the model stops adding trees when the validation error stops improving).
3. Choose the setting with the lowest validation error. The test days play no part.
4. Retrain the chosen setting on the usual training sample (1–21 January), score it ONCE on
   the test days, and compare with the untuned LightGBM of `just train`.
"""

from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import polars as pl

from taxi_trip_duration.config import DEFAULT_MONTH, MODELS_DIR, RESULTS_DIR
from taxi_trip_duration.data import load_clean, time_split, validation_split
from taxi_trip_duration.features import FEATURES, add_features, fit_distance_tables, to_xy
from taxi_trip_duration.models import FIT_PARAMS, LIGHTGBM_SETTINGS, SEED, lightgbm
from taxi_trip_duration.train import DEFAULT_SAMPLE, fit_and_score, mae, prepare, save_best

# The candidates: 3 tree sizes × 2 learning rates = 6 settings.
# n_estimators is not tuned by hand: early stopping finds it for each setting.
CANDIDATES = [
    {"num_leaves": leaves, "learning_rate": rate}
    for leaves in (63, 127, 255)
    for rate in (0.05, 0.1)
]
MAX_TREES = 2000  # an upper limit; early stopping usually stops much sooner
PATIENCE = 50  # stop when 50 new trees in a row bring no improvement on validation


def prepare_tuning(month: str, sample: int = DEFAULT_SAMPLE) -> dict:
    """The fit and validation parts of the TRAINING weeks, with features."""
    train, _test = time_split(load_clean(month), month)  # the test days are set aside here
    fit, validation = validation_split(train, month)
    tables = fit_distance_tables(fit)  # learned from the fit part only
    fit_df = add_features(fit, tables).collect()
    if sample and fit_df.height > sample:
        fit_df = fit_df.sample(n=sample, seed=SEED)
    return {"fit": fit_df, "validation": add_features(validation, tables).collect()}


def try_setting(setting: dict, parts: dict) -> dict:
    """Learn one setting on the fit part, with early stopping on validation."""
    X_fit, y_fit = to_xy(parts["fit"], FEATURES)
    X_val, y_val = to_xy(parts["validation"], FEATURES)
    model = lightgbm(**setting, n_estimators=MAX_TREES)
    model.fit(
        X_fit,
        y_fit,
        # the model learns log(1 + minutes), so the validation target must be on that scale too
        eval_X=X_val,
        eval_y=np.log1p(y_val),
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
        **FIT_PARAMS["lightgbm"],
    )
    trees = model.regressor_.best_iteration_
    return {**setting, "trees": trees, "validation_mae": round(mae(y_val, model.predict(X_val)), 3)}


def untuned_score(month: str) -> float | None:
    """The test score of the default LightGBM, saved by `just train`."""
    path = RESULTS_DIR / f"models_{month}.json"
    if not path.exists():
        return None
    scores = json.loads(path.read_text())["scores"]
    return next((s["mae_min"] for s in scores if s["model"] == "lightgbm"), None)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--month", default=DEFAULT_MONTH, help="year and month, e.g. 2025-01")
    parser.add_argument("--sample", type=int, default=DEFAULT_SAMPLE, help="training trips")
    args = parser.parse_args()

    # Steps 1–3: compare the candidates on the validation week
    parts = prepare_tuning(args.month, args.sample)
    print(f"\nFit:        {parts['fit'].height:,} trips (1–14 Jan, sample)")
    print(f"Validation: {parts['validation'].height:,} trips (15–21 Jan)\n")
    rows = []
    for setting in CANDIDATES:
        print(f"  trying {setting} ...", flush=True)
        rows.append(try_setting(setting, parts))
    table = pl.DataFrame(rows).sort("validation_mae")
    with pl.Config(tbl_hide_dataframe_shape=True, tbl_rows=-1):
        print("\n== Candidates, compared on the validation week (MAE, minutes) ==")
        print(table)

    chosen = table.row(0, named=True)
    settings = {"num_leaves": chosen["num_leaves"], "learning_rate": chosen["learning_rate"]}
    settings["n_estimators"] = chosen["trees"]
    print(f"\nChosen on validation: {settings}")
    print(f"(the default was {LIGHTGBM_SETTINGS})")

    # Step 4: retrain the chosen setting as `just train` does, and score it ONCE on the test days
    data = prepare(args.month, args.sample)
    result = fit_and_score(lightgbm(**settings), data, FEATURES, FIT_PARAMS["lightgbm"])
    before = untuned_score(args.month)
    print("\n== Test days, scored once (MAE, minutes) ==")
    if before is not None:
        print(f"  LightGBM, default settings: {before}")
    print(f"  LightGBM, tuned settings:   {result['mae_min']}")

    path = save_best("lightgbm (tuned)", result["model"], data, result["mae_min"], stem="tuned")
    print(f"\nSaved {path}  ({MODELS_DIR.joinpath(path).stat().st_size / 1e6:.1f} MB)")
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"tuning_{args.month}.json"
    record = {
        "month": args.month,
        "fit_trips": parts["fit"].height,
        "validation_trips": parts["validation"].height,
        "candidates": table.to_dicts(),
        "chosen": settings,
        "default": LIGHTGBM_SETTINGS,
        "test_mae_default": before,
        "test_mae_tuned": result["mae_min"],
    }
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()