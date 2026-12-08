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
    # 04 · The baseline: the score to beat

    A model is only useful if it beats something simple. We score two simple predictions:

    1. **The same duration for every trip**: the median of all training trips.
    2. **The median duration of the same zone pair** (pickup → drop-off) in training.

    The same results come out of the command line: `just baseline` (which also saves them).
    """)


@app.cell
def _():
    import altair as alt
    import polars as pl

    from taxi_trip_duration import baseline as bl
    from taxi_trip_duration import data

    MONTH = "2025-01"
    trips = data.load_clean(MONTH)
    return MONTH, alt, bl, data, pl, trips


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Split by time, not at random

    The model will predict **future** trips, so we test it on trips that come **after** the
    ones it learned from. A random split would mix days, and make the score look better than
    it will be in real life.
    """)


@app.cell
def _(MONTH, alt, data, pl, trips):
    train, test = data.time_split(trips, MONTH)
    cut = data.split_date(MONTH)

    per_day = (
        trips.group_by(day=pl.col("tpep_pickup_datetime").dt.date())
        .agg(trips=pl.len())
        .with_columns(
            part=pl.when(pl.col("day") < cut.date()).then(pl.lit("train")).otherwise(pl.lit("test"))
        )
        .sort("day")
        .collect()
    )
    (
        alt.Chart(per_day)
        .mark_bar()
        .encode(
            x=alt.X("day:T", title=None),
            y=alt.Y("trips:Q", title="Trips"),
            color=alt.Color("part:N", title=None, scale=alt.Scale(domain=["train", "test"])),
            tooltip=["day:T", "part", alt.Tooltip("trips:Q", format=",")],
        )
        .properties(title=f"Train before {cut.date()}, test from {cut.date()}", width=620)
    )
    return test, train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Learn the medians from the training weeks
    """)


@app.cell
def _(bl, train):
    medians = bl.fit_medians(train)
    print(f"Overall median: {medians['overall']:.1f} minutes")
    print(f"Pickup zones:   {medians['pickup'].height}")
    print(f"Zone pairs:     {medians['pair'].height:,}")
    return (medians,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Predict the test week

    A zone pair never seen in training falls back to the median of its pickup zone,
    then to the overall median. How often does that happen?
    """)


@app.cell
def _(bl, medians, test):
    predicted = bl.predict(test, medians)
    bl.coverage(predicted)
    return (predicted,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The scores

    **MAE** (mean absolute error): on average, how many minutes off we are.
    Easy to explain to anyone: *"our estimates are off by X minutes on average"*.
    """)


@app.cell
def _(bl, predicted):
    scores = bl.scores(predicted)
    scores
    return (scores,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Where does the baseline go wrong?

    The zone-pair median ignores the time of day. Does its error change with the hour?
    """)


@app.cell
def _(alt, bl, predicted):
    (
        alt.Chart(bl.error_by_hour(predicted))
        .mark_bar()
        .encode(
            x=alt.X("hour:O", title="Hour of pickup"),
            y=alt.Y("mae_min:Q", title="MAE (minutes)"),
            tooltip=["hour", alt.Tooltip("trips:Q", format=","), "mae_min"],
        )
        .properties(title="Zone-pair baseline: error by hour of the day", width=620)
    )


@app.cell
def _(scores):
    best = scores["mae_min"].min()
    print(f"The score to beat in Lecture 2: {best} minutes.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Takeaway (January 2025)

    - Knowing only the zone pair **halves the error**: 7.39 → **3.85 minutes**. That's the score to beat.
    - The baseline is worst **early in the morning** (5.8 min at 5:00), not at rush hour. It's one number
      for the whole day: too slow for empty roads at dawn, too fast for busy afternoons.
    - **The same trip takes a different time at a different hour**: that's what a model can add.

    Save the result for Lecture 2 with `just baseline`.
    """)


if __name__ == "__main__":
    app.run()
