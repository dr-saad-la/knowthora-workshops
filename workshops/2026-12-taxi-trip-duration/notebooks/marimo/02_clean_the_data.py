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
    # 02 · Clean the data

    The question decides the cleaning. We predict **how long a trip takes**, so we remove
    the trips that would teach the model something false about durations, and **only those**.

    The same rules run from the command line: `just clean` (which also saves the result).
    """)


@app.cell
def _():
    import altair as alt
    import polars as pl

    from taxi_trip_duration import clean as cl
    from taxi_trip_duration import inspect_data as ins

    MONTH = "2025-01"
    trips = ins.load_trips(MONTH)
    return MONTH, alt, cl, ins, pl, trips


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The rules, in order

    A trip is **kept** only if it passes every rule:

    | Rule | Why |
    |---|---|
    | Pickup inside the month | The file contains a few trips from other months |
    | Duration 1 min to 3 h | Below: cancelled trips. Above: a meter left running |
    | Distance above 0, up to 100 miles | Zero or huge distances are recording errors |
    | Average speed up to 80 mph | Faster is impossible in New York: a distance or clock error |
    | Fare above 0 | Zero or negative fares are usually refunds, voided trips or disputes |
    | Known pickup and drop-off zones | Zones 264 and 265 are "Unknown" and "Outside of NYC" |

    **Not a rule:** a missing passenger count. We don't need it to predict a duration,
    so those trips stay.

    Every threshold is a decision, set at the top of `clean.py`:
    """)


@app.cell
def _(cl):
    print(f"duration: {cl.MIN_MINUTES} to {cl.MAX_MINUTES} minutes")
    print(f"distance: up to {cl.MAX_MILES} miles")
    print(f"speed:    up to {cl.MAX_MPH} mph")


@app.cell
def _(MONTH, cl, trips):
    report = cl.cleaning_report(trips, MONTH)
    report
    return (report,)


@app.cell
def _(alt, report):
    (
        alt.Chart(report.slice(1))
        .mark_bar()
        .encode(
            x=alt.X("removed:Q", title="Trips removed"),
            y=alt.Y("step:N", sort=None, title=None),
            tooltip=["step", alt.Tooltip("removed:Q", format=","), "kept_percent"],
        )
        .properties(title="Trips removed by each rule, applied in order", width=520)
    )


@app.cell
def _(report):
    raw, kept = report["remaining"][0], report["remaining"][-1]
    print(f"We keep {kept:,} of {raw:,} trips ({100 * kept / raw:.1f}%).")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Before and after: the trip duration
    """)


@app.cell
def _(MONTH, cl, ins, trips):
    clean = cl.clean_trips(trips, MONTH)

    (
        ins.duration_summary(trips)
        .rename({"minutes": "before"})
        .join(ins.duration_summary(clean).rename({"minutes": "after"}), on="statistic")
    )
    return (clean,)


@app.cell
def _(alt, clean, pl):
    # Count the trips in 2-minute bins with Polars, then chart only the counts:
    # a chart of millions of points would freeze the browser.
    bins = (
        clean.group_by(minutes=(pl.col("duration_min") // 2 * 2))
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
        .properties(title="Trip duration after cleaning", width=620)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The clean data

    Only the columns the next steps need. The drop-off time and the amounts are kept
    **on purpose**: in Lecture 2 they show us what data leakage looks like.
    """)


@app.cell
def _(clean):
    clean.head(10).collect()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Save it

    The notebook only looks. To save the clean file, run in the terminal:

    ```bash
    just clean
    ```

    Next: explore the clean trips, then build the baseline to beat.
    """)


if __name__ == "__main__":
    app.run()
