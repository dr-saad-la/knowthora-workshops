"""The taxi trip duration app, written with Streamlit: same model, same predictions as app.py.

    just streamlit      # opens on http://localhost:8501

Streamlit works differently from Gradio: there are no events to connect. Every time the user
changes a widget, Streamlit runs this whole script again from the top, and each widget
returns its current value. So the answer updates by itself, without a button.
"""

from __future__ import annotations

import streamlit as st

from taxi_trip_duration.config import DEFAULT_MONTH, MODELS_DIR, ZONES_FILE
from taxi_trip_duration.predict import WEEKDAYS, TripPredictor

MODEL_FILE = MODELS_DIR / f"tuned_{DEFAULT_MONTH}.joblib"


@st.cache_resource
def load_predictor() -> TripPredictor:
    """Load the model once, then reuse it on every rerun of the script."""
    return TripPredictor(MODEL_FILE, ZONES_FILE)


def zone_picker(title: str, borough: str, zone: str, key: str) -> tuple[str, str]:
    """A borough, then a zone of that borough. Returns (borough, zone)."""
    st.subheader(title)
    boroughs = predictor.boroughs()
    chosen_borough = st.selectbox(
        "Borough",
        boroughs,
        index=boroughs.index(borough) if borough in boroughs else 0,
        key=f"{key}_borough",
    )
    zones = predictor.zones_in(chosen_borough)
    chosen_zone = st.selectbox(
        "Zone",
        zones,
        index=zones.index(zone) if zone in zones else 0,
        key=f"{key}_zone_{chosen_borough}",  # a new zone list for each borough
    )
    return chosen_borough, chosen_zone


st.set_page_config(page_title="NYC taxi trip duration", page_icon="🚕")

if not MODEL_FILE.exists():
    st.error(f"{MODEL_FILE.name} not found. Tune the model first:  just tune")
    st.stop()
predictor = load_predictor()

st.title("How long will my taxi ride take?")
st.caption(
    "New York City yellow taxis · a LightGBM model trained on real trips · "
    "Knowthora workshop *From Raw Data to a Deployed Model*"
)

left, right = st.columns(2)
with left:
    pickup = zone_picker("Pickup", "Manhattan", "Times Sq/Theatre District", key="pickup")
with right:
    dropoff = zone_picker("Drop-off", "Queens", "JFK Airport", key="dropoff")

day_column, hour_column = st.columns(2)
weekday = day_column.selectbox("Day", WEEKDAYS)
hour = hour_column.slider("Hour of pickup", min_value=0, max_value=23, value=8)

minutes = predictor.predict(*pickup, *dropoff, weekday, hour)
st.metric("Estimated duration", f"About {round(minutes)} minutes")
st.write(f"{pickup[1]} → {dropoff[1]}, {weekday} at {hour:02d}:00.")
st.caption(
    f"On average this model is off by {predictor.mae_min} minutes "
    f"(tested on the last days of {predictor.month} it never saw)."
)