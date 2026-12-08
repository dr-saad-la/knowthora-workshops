import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 06 · Beat the baseline

    Four models, from the simplest to the strongest, against the zone-pair median.
    The models are trained in the terminal with `just train` (it takes a few minutes);
    this notebook reads and explains the results.
    """)


@app.cell
def _():
    import altair as alt
    import polars as pl

    from taxi_trip_duration import evaluate as ev
    from taxi_trip_duration import train as tr

    MONTH = "2025-01"
    results = ev.load_results(MONTH)
    print(f"Trained on {results['train_trips']:,} trips, tested on {results['test_trips']:,} trips")
    return MONTH, alt, ev, pl, results, tr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The scores
    """)


@app.cell
def _(pl, results):
    scores = pl.DataFrame(results["scores"])
    scores
    return (scores,)


@app.cell
def _(alt, scores):
    (
        alt.Chart(scores)
        .mark_bar()
        .encode(
            x=alt.X("mae_min:Q", title="MAE on the test trips (minutes)"),
            y=alt.Y("model:N", sort="x", title=None),
            color=alt.condition(
                alt.datum.model == "baseline: zone-pair median",
                alt.value("#999999"),
                alt.value("#4c78a8"),
            ),
            tooltip=["model", "mae_min", "fit_s", "predict_s"],
        )
        .properties(title="Lower is better: the grey bar is the score to beat", width=520)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Look at more than the score:** `fit_s` and `predict_s` are the seconds to train and to
    predict. A model that is a little better but ten times slower is not always the best choice.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The best model

    `just train` saved the best model with everything it needs: the features and the
    distance tables.
    """)


@app.cell
def _(MONTH, ev):
    best = ev.load_best(MONTH)
    print(f"{best['name']}: {best['mae_min']} minutes, trained on {best['train_trips']:,} trips")
    return (best,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What does it use?

    How much each feature counts in the model's decisions (tree models only).
    """)


@app.cell
def _(best, ev):
    importance = ev.importances(best["model"])
    importance


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Where does it beat the baseline?

    The baseline was worst early in the morning. Did the model fix that?

    *This cell predicts every test trip: it takes a little while.*
    """)


@app.cell
def _(MONTH, alt, best, ev, tr):
    data = tr.prepare(MONTH)
    predictions = ev.test_predictions(data, best["model"])
    by_hour = ev.error_by_hour(predictions)
    (
        alt.Chart(by_hour)
        .mark_line(point=True)
        .encode(
            x=alt.X("hour:O", title="Hour of pickup"),
            y=alt.Y("mae_min:Q", title="MAE (minutes)"),
            color=alt.Color("predictor:N", title=None),
            tooltip=["hour", "predictor", "mae_min"],
        )
        .properties(title="Error by hour: baseline against the best model", width=620)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Takeaway (January 2025, 500,000 training trips)

    | Model | MAE | vs the baseline | Training |
    |---|---|---|---|
    | **LightGBM** | **3.30 min** | **−14%** | 16.3 s |
    | XGBoost | 3.33 min | −14% | 4.3 s |
    | Random forest | 3.42 min | −11% | 2.4 s |
    | baseline: zone-pair median | 3.85 min | | |
    | Linear regression | 4.99 min | +30% (worse) | 2.5 s |

    - **The tree models beat the baseline; linear regression doesn't.** It adds a pickup effect and
      a drop-off effect, so it can't learn that one *particular pair* is slow: the lookup table can.
      More complex is not better; **the right structure** is.
    - **XGBoost is 0.03 min behind LightGBM and nearly 4× faster to train.** Look beyond the score.
    - **The model beats the baseline at every hour.** It fixes the early morning (5:00: 5.8 → 3.8 min),
      gains little in the evening, where the baseline was already good, and stays flat at about
      3.7–3.9 min during the day: what's left is traffic the model can't see.
    - **The saved model weighs 2.7 MB**: small enough to ship in an app.

    Next: tune the best model a little, then ship it as an app.
    """)


if __name__ == "__main__":
    app.run()
