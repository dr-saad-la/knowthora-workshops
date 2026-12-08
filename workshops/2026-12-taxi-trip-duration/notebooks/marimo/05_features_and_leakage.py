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
    # 05 · Features, and the leakage trap

    A model only sees numbers. Features turn what we explored into those numbers.

    **The one rule:** a feature must be known **before the trip starts**, because that's when
    the app predicts. Break the rule, and you get a perfect score with a useless model.
    """)


@app.cell
def _():
    import altair as alt

    from taxi_trip_duration import features as ft
    from taxi_trip_duration import leakage as lk
    from taxi_trip_duration import train as tr

    MONTH = "2025-01"
    SAMPLE = 200_000  # smaller than `just train`, so the cells run fast in class

    data = tr.prepare(MONTH, SAMPLE)
    print(f"Train: {data['train'].height:,} trips · Test: {data['test'].height:,} trips")
    return alt, data, ft, lk


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The features

    | Feature | From | Known before the trip? |
    |---|---|---|
    | `PULocationID`, `DOLocationID` | the zones the customer gives | yes |
    | `hour`, `weekday`, `is_weekend` | the pickup time | yes |
    | `is_airport` | the zones | yes |
    | `est_distance` | the **median distance of the zone pair** in the training weeks | yes |
    """)


@app.cell
def _(data, ft):
    data["train"].select(ft.FEATURES + [ft.TARGET]).head(8)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Why an *estimated* distance?

    The data has `trip_distance`, but the taxi meter records it **at the end of the trip**.
    When a customer asks "how long?", it doesn't exist yet. So we use the typical distance of
    that zone pair. How close is the estimate to the real distance?
    """)


@app.cell
def _(alt, data):
    sample = data["train"].sample(n=5_000, seed=1)
    (
        alt.Chart(sample)
        .mark_circle(size=10, opacity=0.3)
        .encode(
            x=alt.X("est_distance:Q", title="Estimated distance: zone-pair median (miles)"),
            y=alt.Y("trip_distance:Q", title="Real distance: meter (miles)"),
        )
        .properties(title="Estimated against real distance (5,000 trips)", width=460, height=360)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The leakage ladder

    We train the same model (LightGBM) again and again, each time adding information that
    only exists **after** the trip. Watch the score.

    *This cell trains four models: it takes a little while.*
    """)


@app.cell
def _(data, lk):
    ladder = lk.leakage_ladder(data)
    ladder
    return (ladder,)


@app.cell
def _(alt, ladder):
    (
        alt.Chart(ladder)
        .mark_bar()
        .encode(
            x=alt.X("mae_min:Q", title="MAE on the test trips (minutes)"),
            y=alt.Y("features:N", sort=None, title=None),
            tooltip=["features", "mae_min"],
        )
        .properties(title="The more the model cheats, the better it looks", width=520)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How to spot leakage

    January 2025, LightGBM, 500,000 training trips (`just leakage`):

    | Features | MAE |
    |---|---|
    | honest features only | **3.30 min** |
    | + real distance (meter, end of trip) | 2.65 min |
    | + total amount paid (end of trip) | 2.05 min |
    | + pickup and drop-off times | 0.00 min |

    - **A score that's too good to be true** usually is. The last line is "perfect" because the
      duration *is* drop-off time minus pickup time: the model just does the subtraction.
    - **The dangerous one is the innocent-looking one.** The real distance gains 0.65 minutes:
      more than our honest model gains over the baseline (3.85 → 3.30). It's a column of the data,
      it sounds harmless, and it's only known at the end of the trip.
    - **Ask of every feature: when is it known?** If the answer is "after the event we predict",
      it's out, however much it helps the score.
    - `total_amount` is subtle too: the meter computes the fare **from the time and the distance**.

    Only the first line of the ladder is a model we can use. Next: can honest features beat the baseline?
    """)


if __name__ == "__main__":
    app.run()
