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
    # 01 · Meet the data

    One month of New York City yellow taxi trips, exactly as published.
    We **look** before we clean: nothing is changed or saved in this notebook.

    Source: [NYC Taxi & Limousine Commission (TLC), Yellow Taxi Trip Records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

    The same numbers come out of the command line: `just inspect`
    """)


@app.cell
def _():
    import altair as alt
    import polars as pl

    from taxi_trip_duration import inspect_data as ins

    return alt, ins, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Change the month to look at another downloaded month (`just data 2025-02` first).
    """)


@app.cell
def _(ins):
    MONTH = "2025-01"

    trips = ins.load_trips(MONTH)
    ins.overview(trips)
    return MONTH, trips


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Look at `first_pickup` and `last_pickup`: is that really one month?
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The first rows
    """)


@app.cell
def _(trips):
    trips.drop("duration_min").head(10).collect()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The columns
    """)


@app.cell
def _(ins, trips):
    ins.schema(trips)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Missing values
    """)


@app.cell
def _(ins, trips):
    missing = ins.missing_values(trips)
    missing
    return (missing,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Several columns have **exactly the same number** of missing values.
    Same rows, or a coincidence? Let's check instead of guessing.
    """)


@app.cell
def _(ins, missing, trips):
    ins.missing_together(trips, missing["column"].to_list())


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    If `all_missing` equals `any_missing`, the **same trips** miss all these columns at once:
    one cause, not several problems. Which taxi company (`VendorID`) do they come from?
    """)


@app.cell
def _(ins, trips):
    ins.missing_by(trips, "passenger_count", by="VendorID")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data-quality problems

    How many rows each problem affects. A row can have several problems,
    so the last line counts each row once.
    """)


@app.cell
def _(MONTH, ins, trips):
    quality = ins.quality_report(trips, MONTH)
    quality
    return (quality,)


@app.cell
def _(alt, pl, quality):
    (
        alt.Chart(quality.filter(pl.col("problem") != "at least one problem"))
        .mark_bar()
        .encode(
            x=alt.X("percent:Q", title="% of all trips"),
            y=alt.Y("problem:N", sort="-x", title=None),
            tooltip=["problem", alt.Tooltip("rows:Q", format=","), "percent"],
        )
        .properties(title="Share of trips affected by each problem", width=520)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Trip duration, the target we will predict

    Duration = drop-off time − pickup time, in minutes.
    Look at the minimum and the maximum before trusting the mean.
    """)


@app.cell
def _(ins, trips):
    ins.duration_summary(trips)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Change `MAX_MINUTES` to zoom in or out.
    """)


@app.cell
def _(alt, pl, trips):
    MAX_MINUTES = 120

    # Count the trips in 2-minute bins with Polars, then chart only the counts:
    # a chart of millions of points would freeze the browser.
    bins = (
        trips.filter(pl.col("duration_min").is_between(0, MAX_MINUTES, closed="left"))
        .group_by(minutes=(pl.col("duration_min") // 2 * 2))
        .agg(trips=pl.len())
        .sort("minutes")
        .collect()
    )
    (
        alt.Chart(bins)
        .mark_bar()
        .encode(
            x=alt.X("minutes:Q", bin="binned", title="Trip duration (minutes)"),
            x2="minutes_end:Q",
            y=alt.Y("trips:Q", title="Trips"),
            tooltip=["minutes:Q", alt.Tooltip("trips:Q", format=",")],
        )
        .transform_calculate(minutes_end="datum.minutes + 2")
        .properties(title=f"Trip duration, 0 to {MAX_MINUTES} minutes", width=620)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Trips per day
    """)


@app.cell
def _(MONTH, alt, ins, pl, trips):
    start, end = ins.month_bounds(MONTH)
    per_day = (
        trips.filter(pl.col(ins.PICKUP).is_between(start, end, closed="left"))
        .group_by(day=pl.col(ins.PICKUP).dt.date())
        .agg(trips=pl.len())
        .sort("day")
        .collect()
    )
    (
        alt.Chart(per_day)
        .mark_line(point=True)
        .encode(
            x=alt.X("day:T", title=None),
            y=alt.Y("trips:Q", title="Trips"),
            tooltip=["day:T", alt.Tooltip("trips:Q", format=",")],
        )
        .properties(title="Trips per day", width=620)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What we learned (January 2025)

    - **3,475,226 trips**, but 22 of them start in **another month** (31 December, 1 February).
      A file named "January" is not only January.
    - **15.5% of the trips miss the same five columns** (passenger count, rate code, flag,
      congestion surcharge, airport fee), and they are **the same trips**: one cause, not five problems.
    - Durations go from **−51,472 minutes** (a drop-off 36 days *before* the pickup) to
      **5,626 minutes** (almost 4 days). The median is 11.7 minutes: trust the median, not the mean.
    - **4.2% of the fares are zero or negative**, and 2.6% of the distances are zero.
    - "At least one problem" touches **20% of the trips**, but most of it is the missing passenger
      count, which does not matter for predicting a duration.
      **What counts as a problem depends on the question we ask.**

    Next: `just clean`, which keeps the trips we can trust for this question.
    """)


if __name__ == "__main__":
    app.run()
