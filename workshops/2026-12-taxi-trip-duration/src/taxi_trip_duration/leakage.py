"""The leakage demo: how to get a "perfect" model that is useless.

    just leakage            # January 2025, 500,000 training trips

Starts from the honest LightGBM model, then adds, one at a time, information that only
exists AFTER the trip: the real distance, the total amount paid, and finally the pickup
and drop-off times. The score improves at each step, and the last one is "perfect".
None of these models can be used: when a customer asks "how long?", none of this is known.
"""

from __future__ import annotations

import argparse

import polars as pl
from sklearn.linear_model import LinearRegression

from taxi_trip_duration.config import DEFAULT_MONTH
from taxi_trip_duration.features import FEATURES, LEAKY
from taxi_trip_duration.models import FIT_PARAMS, lightgbm
from taxi_trip_duration.train import DEFAULT_SAMPLE, fit_and_score, prepare


def leakage_ladder(data: dict) -> pl.DataFrame:
    """Score the honest model, then the same model with more and more leaked columns."""
    lgb_params = FIT_PARAMS["lightgbm"]  # the zones stay the first two columns
    steps = [("honest features only", lightgbm(), FEATURES, lgb_params)]
    leaked: list[str] = []
    for label, columns in LEAKY.items():
        leaked += columns
        if label == "pickup and drop-off times":
            # The duration IS drop-off minus pickup: a straight line finds it exactly.
            steps.append((f"+ {label} (linear regression)", LinearRegression(), columns, None))
        else:
            steps.append((f"+ {label}", lightgbm(), FEATURES + leaked, lgb_params))
    rows = []
    for label, model, columns, fit_params in steps:
        print(f"  {label} ...", flush=True)
        result = fit_and_score(model, data, columns, fit_params)
        rows.append({"features": label, "mae_min": result["mae_min"]})
    return pl.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--month", default=DEFAULT_MONTH, help="year and month, e.g. 2025-01")
    parser.add_argument("--sample", type=int, default=DEFAULT_SAMPLE, help="training trips")
    args = parser.parse_args()

    data = prepare(args.month, args.sample)
    print()
    table = leakage_ladder(data)
    with pl.Config(tbl_hide_dataframe_shape=True, fmt_str_lengths=60):
        print("\n== The leakage ladder (MAE on the test trips, minutes) ==")
        print(table)
    print("\nThe better the score, the more the model cheats: only the first line is usable.")


if __name__ == "__main__":
    main()
