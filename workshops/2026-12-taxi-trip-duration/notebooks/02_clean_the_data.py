import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import polars as pl

    from taxi_trip_duration import clean as cl
    from taxi_trip_duration import inspect_data as ins

    return alt, cl, ins, mo, pl


@app.cell
def _(mo):
    mo.md("""
    # 02 · Clean the data

    The question decides the cleaning. We predict **how long a trip takes**, so we remove
    the trips that would teach the model something false about durations, and **only those**.

    The same rules run from the command line: `just clean` (which also saves the result).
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
    return (trips,)


@app.cell
def _(cl, mo):
    mo.md(f"""
    ## The rules, in order

    A trip is **kept** only if it passes every rule:

    | Rule | Why |
    |---|---|
    | Pickup inside the month | The file contains a few trips from other months |
    | Duration {cl.MIN_MINUTES} min to {cl.MAX_MINUTES // 60} h | Below: cancelled trips. Above: a meter left running |
    | Distance above 0, up to {cl.MAX_MILES} miles | Zero or huge distances are recording errors |
    | Average speed up to {cl.MAX_MPH} mph | Faster is impossible in New York: a distance or clock error |
    | Fare above 0 | Zero or negative fares are usually refunds, voided trips or disputes |
    | Known pickup and drop-off zones | Zones 264 and 265 are "Unknown" and "Outside of NYC" |

    **Not a rule:** a missing passenger count. We don't need it to predict a duration,
    so those trips stay. Every threshold is a decision: change one in `clean.py` and
    see how the numbers below move.
    """)
    return


@app.cell
def _(cl, month, trips):
    report = cl.cleaning_report(trips, month.value)
    report
    return (report,)


@app.cell
def _(alt, mo, report):
    mo.ui.altair_chart(
        alt.Chart(report.slice(1))
        .mark_bar()
        .encode(
            x=alt.X("removed:Q", title="Trips removed"),
            y=alt.Y("step:N", sort=None, title=None),
            tooltip=["step", alt.Tooltip("removed:Q", format=","), "kept_percent"],
        )
        .properties(title="Trips removed by each rule, applied in order", width=520)
    )
    return


@app.cell
def _(mo, report):
    _raw = report["remaining"][0]
    _kept = report["remaining"][-1]
    mo.md(f"""
    We keep **{_kept:,} of {_raw:,} trips** ({100 * _kept / _raw:.1f}%).
    """)
    return


@app.cell
def _(cl, month, trips):
    clean = cl.clean_trips(trips, month.value)
    return (clean,)


@app.cell
def _(mo):
    mo.md("""
    ## Before and after: the trip duration
    """)
    return


@app.cell
def _(clean, ins, trips):
    (
        ins.duration_summary(trips)
        .rename({"minutes": "before"})
        .join(ins.duration_summary(clean).rename({"minutes": "after"}), on="statistic")
    )
    return


@app.cell
def _(alt, clean, mo, pl):
    # Count the trips in 2-minute bins with Polars, then chart only the counts.
    _bins = (
        clean.group_by(minutes=(pl.col("duration_min") // 2 * 2))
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
        .properties(title="Trip duration after cleaning", width=620)
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## The clean data

    Only the columns the next steps need. The drop-off time and the amounts are kept
    **on purpose**: in Lecture 2 they show us what data leakage looks like.
    """)
    return


@app.cell
def _(clean):
    clean.head(10).collect()
    return


@app.cell
def _(mo):
    mo.md("""
    ## Save it

    The notebook only looks. To save the clean file, run in the terminal:

    ```bash
    just clean
    ```

    Next: explore the clean trips, then build the baseline to beat.
    """)
    return


if __name__ == "__main__":
    app.run()
