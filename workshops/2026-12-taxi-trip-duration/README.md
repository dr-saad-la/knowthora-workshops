# From Raw Data to a Deployed Model

**Predicting NYC taxi trip duration, from an empty folder to a web app.**

A two-lecture workshop, December 2026.

---

## What we build

1. A reproducible Python project with mise, uv and just
2. Clean one month of real NYC taxi trips (about 3.5 million rows) with Polars
3. An honest baseline: the median duration for each pickup → drop-off zone pair
4. Models that try to beat it: linear regression, random forest, XGBoost, LightGBM
5. A Gradio app that predicts the trip duration in minutes

---

## Before you start

Install the tools: **[setup guide](../../setup/install-tools.md)**.

---

## Run the project

From this folder (`workshops/2026-12-taxi-trip-duration`):

```bash
mise install     # installs the pinned versions of uv and just
just setup       # creates the Python environment and installs the packages
just data        # downloads January 2025 (about 60 MB) and the zone table
```

The data goes to a `datasets` folder in your home directory, created automatically:

| System | Folder |
|---|---|
| macOS | `/Users/<you>/datasets/nyc-taxi/raw` |
| Linux | `/home/<you>/datasets/nyc-taxi/raw` |
| Windows | `C:\Users\<you>\datasets\nyc-taxi\raw` |

Run `just where` to see the folder on your machine. To use another folder, set the `DATASET_DIR` environment variable.

Run `just` to list all the commands.

## Lecture 1

| Step | Command | Notebook |
|---|---|---|
| Meet the data | `just inspect` | `just notebook 01_meet_the_data` |
| Clean the data | `just clean` | `just notebook 02_clean_the_data` |
| Explore | | `just notebook 03_explore` |
| The baseline | `just baseline` | `just notebook 04_baseline` |

## Lecture 2

| Step | Command | Notebook |
|---|---|---|
| Features and the leakage trap | `just leakage` | `just notebook 05_features_and_leakage` |
| Beat the baseline | `just train` | `just notebook 06_beat_the_baseline` |

`just train` uses a random sample of 500,000 training trips. To train on more:
`just train 2025-01 1000000`.

`just notebook` opens JupyterLab. In VS Code, open the `.ipynb` file and choose the kernel
from this folder's `.venv`.

## Project layout

```
src/taxi_trip_duration/   the code: one module per step, used by the commands and the notebooks
notebooks/                Jupyter notebooks: the same steps, with charts and explanations
results/                  the scores, saved by `just baseline` and `just train` (committed)
models/                   the best model, saved by `just train` (not committed: too big)
justfile                  the commands
mise.toml                 pinned tool versions (uv, just)
pyproject.toml, uv.lock   the Python packages
```

---

## Data

NYC Taxi & Limousine Commission (TLC), Yellow Taxi Trip Records, public open data:
<https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>

The data is downloaded by the project and is not stored in this repository.
