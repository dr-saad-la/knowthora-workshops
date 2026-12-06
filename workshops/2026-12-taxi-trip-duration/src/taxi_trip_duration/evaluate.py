"""Look inside the results: where does the model beat the baseline, and what does it use?

Used by notebooks/06_beat_the_baseline.ipynb.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import polars as pl

from taxi_trip_duration import baseline
from taxi_trip_duration.config import MODELS_DIR, RESULTS_DIR
from taxi_trip_duration.features import FEATURES, TARGET


def load_results(month: str) -> dict:
    """The scores saved by `just train`."""
    path = RESULTS_DIR / f"models_{month}.json"
    if not path.exists():
        raise SystemExit(f"{path.name} not found. Train the models first:  just train {month}")
    return json.loads(path.read_text())


def load_best(month: str) -> dict:
    """The best model saved by `just train`, with its features and distance tables."""
    path = MODELS_DIR / f"best_{month}.joblib"
    if not path.exists():
        raise SystemExit(f"{path.name} not found. Train the models first:  just train {month}")
    return joblib.load(path)


def test_predictions(data: dict, model) -> pl.DataFrame:
    """Every test trip with the real duration, the baseline's and the model's prediction."""
    medians = baseline.fit_medians(data["train_all"])
    test = baseline.predict(data["test"].lazy(), medians).collect()
    predicted = model.predict(test.select(FEATURES).to_numpy().astype(np.float64))
    return test.select("hour", "weekday", TARGET, baseline_pred="pred_pair").with_columns(
        model_pred=pl.Series(predicted)
    )


def error_by_hour(predictions: pl.DataFrame) -> pl.DataFrame:
    """MAE of the baseline and of the model for each hour, in long format for charts."""
    y = pl.col(TARGET)
    return (
        predictions.group_by("hour")
        .agg(
            baseline=(y - pl.col("baseline_pred")).abs().mean(),
            model=(y - pl.col("model_pred")).abs().mean(),
        )
        .unpivot(index="hour", variable_name="predictor", value_name="mae_min")
        .with_columns(pl.col("mae_min").round(2))
        .sort("hour", "predictor")
    )


def importances(model) -> pl.DataFrame | None:
    """How much each feature is used by a tree model (None for linear regression)."""
    inner = getattr(model, "regressor_", model)
    values = getattr(inner, "feature_importances_", None)
    if values is None:
        return None
    values = np.asarray(values, dtype=float)
    return pl.DataFrame(
        {"feature": FEATURES, "importance": (100 * values / values.sum()).round(1)}
    ).sort("importance", descending=True)
