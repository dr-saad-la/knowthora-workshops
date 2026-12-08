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
    # 03 · Explore: what makes a trip long?

    Before any model, we ask the data simple questions. Each answer points to a **feature**
    we will give the models in Lecture 2.

    We explore the **training weeks only** (the first three weeks of the month): the test week
    stays unseen, as it will be for the models.
    """)


@app.cell
def _():
    import altair as alt
    import polars as pl

    from taxi_trip_duration import data
    from taxi_trip_duration import explore as ex

    MONTH = "2025-01"
    train, _ = data.time_split(data.load_clean(MONTH), MONTH)
    zones = data.load_zones()
    print(f"Training trips: {train.select(pl.len()).collect().item():,}")
    return alt, ex, train, zones


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Does the hour of the day matter?
    """)


@app.cell
def _(alt, ex, train):
    hours = ex.by_hour(train)
    (
        alt.Chart(hours)
        .mark_line(point=True)
        .encode(
            x=alt.X("hour:O", title="Hour of pickup"),
            y=alt.Y("median_min:Q", title="Median duration (minutes)"),
            tooltip=[
                "hour",
                alt.Tooltip("trips:Q", format=","),
                alt.Tooltip("median_min:Q", format=".1f"),
            ],
        )
        .properties(title="Median trip duration by hour of the day", width=620)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Does the day of the week matter?
    """)


@app.cell
def _(alt, ex, train):
    weekdays = ex.by_weekday(train)
    (
        alt.Chart(weekdays)
        .mark_bar()
        .encode(
            x=alt.X("weekday:N", sort=ex.WEEKDAYS, title=None),
            y=alt.Y("median_min:Q", title="Median duration (minutes)"),
            tooltip=[
                "weekday",
                alt.Tooltip("trips:Q", format=","),
                alt.Tooltip("median_min:Q", format=".1f"),
            ],
        )
        .properties(title="Median trip duration by day of the week", width=420)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Hour and day together: where are the rush hours?
    """)


@app.cell
def _(alt, ex, train):
    (
        alt.Chart(ex.by_hour_and_weekday(train))
        .mark_rect()
        .encode(
            x=alt.X("hour:O", title="Hour of pickup"),
            y=alt.Y("weekday:N", sort=ex.WEEKDAYS, title=None),
            color=alt.Color("median_min:Q", title="Median (min)", scale=alt.Scale(scheme="blues")),
            tooltip=["weekday", "hour", alt.Tooltip("median_min:Q", format=".1f")],
        )
        .properties(title="Median trip duration by hour and day", width=620)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Where does the trip start?
    """)


@app.cell
def _(ex, train, zones):
    ex.by_borough(train, zones)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. The most frequent trips
    """)


@app.cell
def _(ex, train, zones):
    ex.top_pairs(train, zones, n=15)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Airport trips
    """)


@app.cell
def _(ex, train):
    ex.airport_trips(train)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Distance and duration

    A random sample of 5,000 trips: a chart of millions of points would freeze the browser.
    """)


@app.cell
def _(alt, ex, train):
    (
        alt.Chart(ex.distance_sample(train))
        .mark_circle(size=12, opacity=0.3)
        .encode(
            x=alt.X("trip_distance:Q", title="Distance (miles)"),
            y=alt.Y("duration_min:Q", title="Duration (minutes)"),
        )
        .properties(title="Distance against duration (5,000 trips)", width=520, height=360)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What we learned (January 2025): the features for Lecture 2

    | What we saw | Feature |
    |---|---|
    | By hour alone, the median barely moves (10.4 to 12.3 min) | `hour`, but not on its own |
    | Weekday afternoons (11:00–17:00) are the slowest; weekend mornings (8:00–11:00) the fastest, about 9 min | `hour` **and** `weekday` together, `is_weekend` |
    | A dark spot at 4:00 on Monday and Thursday | to check: early airport trips? |
    | Where the trip starts and ends matters a lot | `PULocationID`, `DOLocationID`, `borough` |
    | Distance explains a lot, but trips of the same distance take very different times | `trip_distance` |
    | Airport trips behave differently | `is_airport` |

    **The lesson:** a feature can look useless alone (the hour) and matter a lot in combination
    (the hour on a given day). Tree models like XGBoost and LightGBM find these combinations by themselves.

    Next: the baseline, the score these features must beat.
    """)


if __name__ == "__main__":
    app.run()
