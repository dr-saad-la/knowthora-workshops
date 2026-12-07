"""Predict the duration of ONE trip, before it starts: what the app calls.

    predictor = TripPredictor(model_file, zones_file)
    predictor.predict("Manhattan", "Times Sq/Theatre District", "Queens", "JFK Airport",
                      weekday="Monday", hour=8)
    # -> 52.3   (minutes)

This file only uses outside libraries (numpy, polars, joblib), never the rest of the project,
so it can be copied as it is next to the app on Hugging Face Spaces.
The features it builds for one trip MUST match `features.add_features`, which built them for
the training trips: same columns, same meaning, same order.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import polars as pl

AIRPORT_ZONES = (1, 132, 138)  # Newark, JFK, LaGuardia
UNKNOWN_ZONES = (264, 265)  # "Unknown" and "Outside of NYC": removed by the cleaning
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


class TripPredictor:
    """A saved model, the zone names, and everything needed to predict one trip."""

    def __init__(self, model_file: Path | str, zones_file: Path | str) -> None:
        saved = joblib.load(model_file)
        self.model = saved["model"]
        self.features: list[str] = saved["features"]
        self.name: str = saved["name"]
        self.month: str = saved["month"]
        self.mae_min: float = saved["mae_min"]

        # The estimated distance, learned from the training trips (see features.py)
        tables = saved["tables"]
        self.pair_miles = {(pu, do): miles for pu, do, miles in tables["pair"].iter_rows()}
        self.pickup_miles = dict(tables["pickup"].iter_rows())
        self.overall_miles: float = tables["overall"]

        # Zone names → zone numbers. A few names appear twice in the TLC table (e.g. "Corona"
        # has two zone numbers in Queens): we keep the first one.
        zones = pl.read_csv(zones_file).filter(~pl.col("LocationID").is_in(UNKNOWN_ZONES))
        self.zone_ids: dict[tuple[str, str], int] = {}
        for zone_id, borough, zone in zones.select("LocationID", "Borough", "Zone").iter_rows():
            self.zone_ids.setdefault((borough, zone), zone_id)

    def boroughs(self) -> list[str]:
        """The boroughs, for the first dropdown."""
        return sorted({borough for borough, _ in self.zone_ids})

    def zones_in(self, borough: str) -> list[str]:
        """The zones of one borough, for the second dropdown."""
        return sorted(zone for b, zone in self.zone_ids if b == borough)

    def estimated_distance(self, pickup: int, dropoff: int) -> float:
        """Median distance of the zone pair; else of the pickup zone; else of all trips."""
        if (pickup, dropoff) in self.pair_miles:
            return self.pair_miles[(pickup, dropoff)]
        return self.pickup_miles.get(pickup, self.overall_miles)

    def features_of(self, pickup: int, dropoff: int, weekday: str, hour: int) -> dict:
        """The features of one trip, with the same names and meaning as in training."""
        day = WEEKDAYS.index(weekday) + 1  # 1 = Monday ... 7 = Sunday, as Polars counts
        return {
            "PULocationID": pickup,
            "DOLocationID": dropoff,
            "hour": hour,
            "weekday": day,
            "est_distance": self.estimated_distance(pickup, dropoff),
            "is_weekend": int(day >= 6),
            "is_airport": int(pickup in AIRPORT_ZONES or dropoff in AIRPORT_ZONES),
        }

    def predict_ids(self, pickup: int, dropoff: int, weekday: str, hour: int) -> float:
        """Predicted duration in minutes, from zone numbers."""
        row = self.features_of(pickup, dropoff, weekday, hour)
        X = np.array([[row[name] for name in self.features]], dtype=np.float64)
        return float(self.model.predict(X)[0])

    def predict(
        self,
        pickup_borough: str,
        pickup_zone: str,
        dropoff_borough: str,
        dropoff_zone: str,
        weekday: str,
        hour: int,
    ) -> float:
        """Predicted duration in minutes, from zone names: what the app calls."""
        pickup = self.zone_ids[(pickup_borough, pickup_zone)]
        dropoff = self.zone_ids[(dropoff_borough, dropoff_zone)]
        return self.predict_ids(pickup, dropoff, weekday, hour)