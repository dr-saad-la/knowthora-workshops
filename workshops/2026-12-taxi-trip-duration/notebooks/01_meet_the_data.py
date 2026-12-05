import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import polars as pl

    from taxi_trip_duration import inspect_data as ins
    from taxi_trip_duration.config import SOURCE, SOURCE_URL

    return SOURCE, SOURCE_URL, alt, ins, mo, pl


@app.cell
def _(SOURCE, SOURCE_URL, mo):
    mo.md(f"""
    # 01 · Meet the data

    One month of New York City yellow taxi trips, exactly as published.
    We **look** before we clean: nothing is changed or saved in this notebook.

    Source: [{SOURCE}]({SOURCE_URL})

    The same numbers come out of the command line: `just inspect`
    """)
    return


@app.cell
def _(mo):
    month = mo.ui.text(value="2025-01", label="Month")
    month
    return (month,)


@app.cell
def _(ins, month):
    trips = ins.load_trips(month.value)
    overview = ins.overview(trips)
    overview
    return overview, trips


@app.cell
def _(mo, overview):
    _o = overview.row(0, named=True)
    mo.md(f"""
    **{_o["rows"]:,} trips** and **{_o["columns"]} columns**.
    The pickups run from **{_o["first_pickup"]}** to **{_o["last_pickup"]}**:
    is that really one month?
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## The first rows
    """)
    return


@app.cell
def _(trips):
    trips.drop("duration_min").head(10).collect()
    return


@app.cell
def _(mo):
    mo.md("""
    ## The columns
    """)
    return


@app.cell
def _(ins, trips):
    ins.schema(trips)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Missing values
    """)
    return


@app.cell
def _(ins, trips):
    ins.missing_values(trips)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Data-quality problems

    How many rows each problem affects. A row can have several problems,
    so the last line counts each row once.
    """)
    return


@app.cell
def _(ins, month, trips):
    quality = ins.quality_report(trips, month.value)
    quality
    return (quality,)


@app.cell
def _(alt, mo, pl, quality):
    mo.ui.altair_chart(
        alt.Chart(quality.filter(pl.col("problem") != "at least one problem"))
        .mark_bar()
        .encode(
            x=alt.X("percent:Q", title="% of all trips"),
            y=alt.Y("problem:N", sort="-x", title=None),
            tooltip=["problem", alt.Tooltip("rows:Q", format=","), "percent"],
        )
        .properties(title="Share of trips affected by each problem", width=520)
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## Trip duration, the target we will predict

    Duration = drop-off time − pickup time, in minutes.
    Look at the minimum and the maximum before trusting the mean.
    """)
    return


@app.cell
def _(ins, trips):
    ins.duration_summary(trips)
    return


@app.cell
def _(mo):
    max_minutes = mo.ui.slider(30, 300, value=120, step=10, label="Show durations up to (minutes)")
    max_minutes
    return (max_minutes,)


@app.cell
def _(alt, max_minutes, mo, pl, trips):
    # Count the trips in 2-minute bins with Polars, then chart only the counts:
    # a chart of millions of points would freeze the browser.
    _bins = (
        trips.filter(pl.col("duration_min").is_between(0, max_minutes.value, closed="left"))
        .group_by(minutes=(pl.col("duration_min") // 2 * 2))
        .agg(trips=pl.len())
        .sort("minutes")
        .collect()
    )
    mo.ui.altair_chart(
        alt.Chart(_bins)
        .mark_bar()
        .encode(
            x=alt.X("minutes:Q", bin="binned", title="Trip duration (minutes)"),
            x2="minutes_end:Q",
            y=alt.Y("trips:Q", title="Trips"),
            tooltip=["minutes:Q", alt.Tooltip("trips:Q", format=",")],
        )
        .transform_calculate(minutes_end="datum.minutes + 2")
        .properties(title=f"Trip duration, 0 to {max_minutes.value} minutes", width=620)
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## Trips per day
    """)
    return


@app.cell
def _(alt, ins, mo, month, pl, trips):
    _start, _end = ins.month_bounds(month.value)
    _per_day = (
        trips.filter(pl.col(ins.PICKUP).is_between(_start, _end, closed="left"))
        .group_by(day=pl.col(ins.PICKUP).dt.date())
        .agg(trips=pl.len())
        .sort("day")
        .collect()
    )
    mo.ui.altair_chart(
        alt.Chart(_per_day)
        .mark_line(point=True)
        .encode(
            x=alt.X("day:T", title=None),
            y=alt.Y("trips:Q", title="Trips"),
            tooltip=["day:T", alt.Tooltip("trips:Q", format=",")],
        )
        .properties(title="Trips per day", width=620)
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## What we learned

    - The file holds a few trips from **other months**: the month filter is part of the cleaning.
    - Some trips end **before they start**, and some last **many hours**: the duration needs limits.
    - **Zero distances**, **negative fares** and **missing passenger counts** are real and frequent.

    Next: `just clean`, which fixes each of these and writes a clean file.
    """)
    return


if __name__ == "__main__":
    app.run()
