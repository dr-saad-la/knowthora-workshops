"""The taxi trip duration app: pick two zones, a day and an hour, get the duration.

    just app          # opens on http://127.0.0.1:7860
    just share        # same, plus a temporary public link (*.gradio.live) to your laptop

The same file runs in two places:
  * in the project, it uses the model saved by `just tune` and the downloaded zone table;
  * on Hugging Face Spaces, model.joblib and taxi_zone_lookup.csv are copied next to it,
    with predict.py in a small taxi_trip_duration/ folder, and it uses those.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr

from taxi_trip_duration.predict import WEEKDAYS, TripPredictor

HERE = Path(__file__).resolve().parent

if (HERE / "model.joblib").exists():  # on Hugging Face Spaces: the files sit next to this one
    MODEL_FILE = HERE / "model.joblib"
    ZONES_FILE = HERE / "taxi_zone_lookup.csv"
else:  # in the project: the model saved by `just tune`, the downloaded zone table
    from taxi_trip_duration.config import DEFAULT_MONTH, MODELS_DIR, ZONES_FILE

    MODEL_FILE = MODELS_DIR / f"tuned_{DEFAULT_MONTH}.joblib"
    if not MODEL_FILE.exists():
        raise SystemExit(f"{MODEL_FILE.name} not found. Tune the model first:  just tune")

predictor = TripPredictor(MODEL_FILE, ZONES_FILE)


def first_zone(borough: str, preferred: str) -> str:
    """A sensible default zone: the preferred one if it exists, else the first of the list."""
    zones = predictor.zones_in(borough)
    return preferred if preferred in zones else zones[0]


def update_zones(borough: str) -> gr.Dropdown:
    """When a borough is chosen, show only its zones."""
    zones = predictor.zones_in(borough)
    return gr.Dropdown(choices=zones, value=zones[0])


def estimate(
    pickup_borough: str,
    pickup_zone: str,
    dropoff_borough: str,
    dropoff_zone: str,
    weekday: str,
    hour: int,
) -> str:
    """The answer shown to the user."""
    if not (pickup_zone and dropoff_zone):
        return "Choose a pickup and a drop-off zone."
    minutes = predictor.predict(
        pickup_borough, pickup_zone, dropoff_borough, dropoff_zone, weekday, int(hour)
    )
    return (
        f"## About {round(minutes)} minutes\n\n"
        f"{pickup_zone} → {dropoff_zone}, {weekday} at {int(hour):02d}:00.\n\n"
        f"On average this model is off by **{predictor.mae_min} minutes** "
        f"(tested on the last days of {predictor.month} it never saw)."
    )


boroughs = predictor.boroughs()
start_borough = "Manhattan" if "Manhattan" in boroughs else boroughs[0]
end_borough = "Queens" if "Queens" in boroughs else boroughs[0]

with gr.Blocks(title="NYC taxi trip duration") as demo:
    gr.Markdown(
        "# How long will my taxi ride take?\n"
        "New York City yellow taxis · a LightGBM model trained on real trips · "
        "Knowthora workshop *From Raw Data to a Deployed Model*"
    )
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Pickup")
            pickup_borough = gr.Dropdown(boroughs, value=start_borough, label="Borough")
            pickup_zone = gr.Dropdown(
                predictor.zones_in(start_borough),
                value=first_zone(start_borough, "Times Sq/Theatre District"),
                label="Zone",
            )
        with gr.Column():
            gr.Markdown("### Drop-off")
            dropoff_borough = gr.Dropdown(boroughs, value=end_borough, label="Borough")
            dropoff_zone = gr.Dropdown(
                predictor.zones_in(end_borough),
                value=first_zone(end_borough, "JFK Airport"),
                label="Zone",
            )
    with gr.Row():
        weekday = gr.Dropdown(WEEKDAYS, value="Monday", label="Day")
        hour = gr.Slider(0, 23, value=8, step=1, label="Hour of pickup")
    button = gr.Button("Estimate the duration", variant="primary")
    answer = gr.Markdown()

    pickup_borough.change(update_zones, inputs=pickup_borough, outputs=pickup_zone)
    dropoff_borough.change(update_zones, inputs=dropoff_borough, outputs=dropoff_zone)
    inputs = [pickup_borough, pickup_zone, dropoff_borough, dropoff_zone, weekday, hour]
    button.click(estimate, inputs=inputs, outputs=answer)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The taxi trip duration app (Gradio).")
    parser.add_argument(
        "--share",
        action="store_true",
        help="also create a temporary public link to this laptop (expires after about 72 h)",
    )
    args = parser.parse_args()
    # share=True opens a tunnel from a public *.gradio.live address to the app running here:
    # the model still runs on this laptop, and the link works only while the app runs.
    demo.launch(share=args.share)