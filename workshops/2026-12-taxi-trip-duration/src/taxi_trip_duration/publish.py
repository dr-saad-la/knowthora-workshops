"""Publish the app on Hugging Face Spaces: each participant publishes their own model.

    just space         # build the Space folder only (build/space), to look inside
    just publish       # build it, then upload it to <your-username>/nyc-taxi-trip-duration

Log in once first:  uv run --group publish hf auth login   (with a token that can Write)

Hosting a Gradio Space needs a Hugging Face PRO account: on a free account, Hugging Face
refuses to create the Space (error 402, Payment Required). Without PRO, use `just share`
instead: a temporary public link to the app running on your laptop.

The Space receives exactly what the app needs to run, nothing else:

    app.py                          the same file as app/app.py
    taxi_trip_duration/predict.py   the bridge between zone names and the model
    model.joblib                    YOUR tuned model, saved by `just tune`
    taxi_zone_lookup.csv            the zone names
    requirements.txt                the packages, pinned to the versions that trained the model
    README.md                       the Space settings: Gradio version, Python version, title
"""

from __future__ import annotations

import argparse
import shutil
import sys
from importlib.metadata import version

import joblib
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

from taxi_trip_duration.config import DEFAULT_MONTH, MODELS_DIR, PROJECT_DIR, ZONES_FILE

BUILD_DIR = PROJECT_DIR / "build" / "space"
SPACE_NAME = "nyc-taxi-trip-duration"

# What the app imports at run time, besides Gradio (which the Space installs itself).
# Pinned to the versions on this machine: a model saved with one version of scikit-learn
# or LightGBM is only guaranteed to load with that same version.
RUNTIME_PACKAGES = ["polars", "numpy", "joblib", "scikit-learn", "lightgbm"]


def readme(month: str, saved: dict) -> str:
    """The Space's README: the YAML block at the top configures the Space."""
    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    return f"""---
title: NYC taxi trip duration
emoji: 🚕
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: {version("gradio")}
python_version: "{python}"
app_file: app.py
pinned: false
---

# How long will my taxi ride take?

Pick a pickup zone, a drop-off zone, a day and an hour: the app estimates the duration
of a New York City yellow taxi trip.

- **Model:** {saved["name"]}, trained on {saved["train_trips"]:,} trips of {month}
- **Error:** {saved["mae_min"]} minutes on average, on the last days of {month} it never saw
- **Data:** NYC Taxi & Limousine Commission (TLC), Yellow Taxi Trip Records

Built in the Knowthora workshop *From Raw Data to a Deployed Model*.
"""


def build(month: str) -> dict:
    """Copy everything the Space needs into build/space, starting from an empty folder."""
    model_file = MODELS_DIR / f"tuned_{month}.joblib"
    if not model_file.exists():
        raise SystemExit(f"{model_file.name} not found. Tune the model first:  just tune {month}")
    if not ZONES_FILE.exists():
        raise SystemExit(f"{ZONES_FILE.name} not found. Download it first:  just data {month}")

    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)  # start clean: no leftovers from an earlier build
    (BUILD_DIR / "taxi_trip_duration").mkdir(parents=True)

    package = PROJECT_DIR / "src" / "taxi_trip_duration"
    shutil.copy(PROJECT_DIR / "app" / "app.py", BUILD_DIR / "app.py")
    shutil.copy(package / "__init__.py", BUILD_DIR / "taxi_trip_duration" / "__init__.py")
    shutil.copy(package / "predict.py", BUILD_DIR / "taxi_trip_duration" / "predict.py")
    shutil.copy(model_file, BUILD_DIR / "model.joblib")
    shutil.copy(ZONES_FILE, BUILD_DIR / "taxi_zone_lookup.csv")

    pins = [f"{name}=={version(name)}" for name in RUNTIME_PACKAGES]
    (BUILD_DIR / "requirements.txt").write_text("\n".join(pins) + "\n")

    saved = joblib.load(model_file)
    (BUILD_DIR / "README.md").write_text(readme(month, saved), encoding="utf-8")
    return saved


def upload(month: str, saved: dict, space_name: str) -> str:
    """Create the Space if needed, then upload the folder in one commit. Returns its URL."""
    api = HfApi()
    try:
        user = api.whoami()["name"]
    except LocalTokenNotFoundError:
        raise SystemExit(
            "You are not logged in to Hugging Face. Run once:\n"
            "    uv run --group publish hf auth login\n"
            "with a token that can Write (https://huggingface.co/settings/tokens)."
        ) from None

    repo_id = f"{user}/{space_name}"
    try:
        api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    except HfHubHTTPError as error:
        if error.response.status_code != 402:  # 402 = Payment Required
            raise
        raise SystemExit(
            "Hugging Face requires a PRO subscription to host Gradio Spaces.\n"
            "Without one, share the app from your laptop instead:\n"
            "    just share\n"
            "or subscribe at https://huggingface.co/pro and run `just publish` again."
        ) from None
    api.upload_folder(
        repo_id=repo_id,
        repo_type="space",
        folder_path=BUILD_DIR,
        commit_message=f"Publish the {month} model (MAE {saved['mae_min']} min)",
    )
    return f"https://huggingface.co/spaces/{repo_id}"

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--month", default=DEFAULT_MONTH, help="year and month, e.g. 2025-01")
    parser.add_argument("--name", default=SPACE_NAME, help="the Space's name on Hugging Face")
    parser.add_argument("--build-only", action="store_true", help="build the folder, no upload")
    args = parser.parse_args()

    saved = build(args.month)
    print(f"Built {BUILD_DIR}")
    for path in sorted(p for p in BUILD_DIR.rglob("*") if p.is_file()):
        size = path.stat().st_size
        shown = f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{size / 1e3:.1f} KB"
        print(f"  {str(path.relative_to(BUILD_DIR)):<32} {shown:>9}")
    if args.build_only:
        return

    print("\nUploading to Hugging Face ...")
    url = upload(args.month, saved, args.name)
    print(f"\nPublished: {url}")
    print("The Space builds for a minute or two, then the app opens at that link.")


if __name__ == "__main__":
    main()