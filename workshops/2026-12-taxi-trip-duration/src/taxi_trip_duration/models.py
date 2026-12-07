"""The four models of Lecture 2, from the simplest to the strongest.

Every model learns the LOG of the duration, then converts its predictions back to minutes.
Durations are skewed (most trips are short, a few are long), and on the log scale a
2-minute error on a 5-minute trip counts more than on a 60-minute trip, as it should.
`TransformedTargetRegressor` does the conversion both ways, so each model is ONE object
that takes features and returns minutes: that's what we save and what the app loads.
"""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from taxi_trip_duration.features import CATEGORICAL, FEATURES

SEED = 42
CATEGORICAL_IDX = [FEATURES.index(c) for c in CATEGORICAL]
ZONE_IDX = [FEATURES.index("PULocationID"), FEATURES.index("DOLocationID")]


def in_minutes(model) -> TransformedTargetRegressor:
    """Train on log(1 + minutes), predict in minutes."""
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def linear_regression() -> TransformedTargetRegressor:
    """A straight line per feature. Zones, hours and weekdays become one-hot columns."""
    one_hot = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_IDX)],
        remainder="passthrough",
    )
    return in_minutes(make_pipeline(one_hot, LinearRegression()))


def random_forest() -> TransformedTargetRegressor:
    """Many deep trees on random subsets of trips, averaged."""
    return in_minutes(
        RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=10,
            max_features=0.5,
            n_jobs=-1,
            random_state=SEED,
        )
    )


def xgboost() -> TransformedTargetRegressor:
    """Gradient boosting: each new tree corrects the errors of the previous ones."""
    feature_types = ["c" if i in ZONE_IDX else "q" for i in range(len(FEATURES))]
    return in_minutes(
        XGBRegressor(
            n_estimators=500,
            learning_rate=0.1,
            max_depth=8,
            tree_method="hist",
            enable_categorical=True,
            feature_types=feature_types,
            max_cat_to_onehot=1,
            n_jobs=-1,
            random_state=SEED,
        )
    )


# The settings `just train` uses for LightGBM. `just tune` tries others.
LIGHTGBM_SETTINGS = {"n_estimators": 500, "learning_rate": 0.1, "num_leaves": 127}


def lightgbm(**settings) -> TransformedTargetRegressor:
    """Gradient boosting too, with leaf-wise trees: often faster on large data.

    Called with no arguments, it uses LIGHTGBM_SETTINGS. Any setting passed replaces the
    default one, e.g. lightgbm(num_leaves=255, learning_rate=0.05).
    """
    return in_minutes(
        LGBMRegressor(
            **{**LIGHTGBM_SETTINGS, **settings},
            n_jobs=-1,
            random_state=SEED,
            verbose=-1,
        )
    )

# Extra arguments some models need at fit time: LightGBM takes its categorical columns there
FIT_PARAMS = {"lightgbm": {"categorical_feature": ZONE_IDX}}

MODELS = {
    "linear regression": linear_regression,
    "random forest": random_forest,
    "xgboost": xgboost,
    "lightgbm": lightgbm,
}
