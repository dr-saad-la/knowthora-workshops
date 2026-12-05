"""Download one month of NYC yellow taxi trips and the taxi zone table.

    just data              # January 2025 (the default)
    just data 2025-02      # another month

The files go to <DATASET_DIR>/nyc-taxi/raw/ (see config.py: by default a "datasets"
folder in your home directory, created if needed). Works the same on macOS, Linux
and Windows. Files already downloaded are not downloaded again.
"""

from __future__ import annotations

import argparse
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import polars as pl
from config import (
    DEFAULT_MONTH,
    RAW_DIR,
    SOURCE,
    ZONES_FILE,
    ZONES_URL,
    trips_file,
    trips_url,
)

CHUNK = 1024 * 1024  # read 1 MB at a time


def mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.0f} KB"


def show_progress(name: str, done: int, total: int, start: float) -> None:
    speed = done / max(time.perf_counter() - start, 1e-6)
    if total:
        width = 30
        filled = int(width * done / total)
        bar = "#" * filled + "-" * (width - filled)
        line = f"  {name}  [{bar}] {done / total:4.0%}  {mb(done)} / {mb(total)}  {mb(int(speed))}/s"
    else:
        line = f"  {name}  {mb(done)}  {mb(int(speed))}/s"
    print("\r" + line, end="", flush=True)


def download(url: str, dest: Path) -> None:
    """Download url to dest, unless dest is already there."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  {dest.name}  already downloaded ({mb(dest.stat().st_size)})")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")  # renamed to dest only when complete
    request = urllib.request.Request(url, headers={"User-Agent": "knowthora-workshops"})
    start = time.perf_counter()

    try:
        with (
            urllib.request.urlopen(request, timeout=60) as response,
            part.open("wb") as out,
        ):
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while chunk := response.read(CHUNK):
                out.write(chunk)
                done += len(chunk)
                show_progress(dest.name, done, total, start)
    except urllib.error.HTTPError as e:
        part.unlink(missing_ok=True)
        if e.code in (403, 404):
            raise SystemExit(
                f"\n  {dest.name}: not available (HTTP {e.code}). "
                "This month is probably not published yet: try an earlier one."
            ) from None
        raise SystemExit(f"\n  {dest.name}: download failed (HTTP {e.code}).") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        part.unlink(missing_ok=True)
        raise SystemExit(
            f"\n  {dest.name}: download failed ({e}).\n"
            "  Check your internet connection and run `just data` again."
        ) from None
    except KeyboardInterrupt:
        part.unlink(missing_ok=True)
        raise SystemExit(
            "\n  Stopped. Run `just data` again to restart the download."
        ) from None

    part.replace(dest)
    print()


def check(month: str) -> None:
    """Open the files to make sure they are complete, and show what we got."""
    trips = pl.scan_parquet(trips_file(month))
    summary = trips.select(
        pl.len().alias("trips"),
        pl.col("tpep_pickup_datetime").min().alias("first"),
        pl.col("tpep_pickup_datetime").max().alias("last"),
    ).collect()
    zones = pl.read_csv(ZONES_FILE)

    print(
        f"\n  trips   {summary['trips'][0]:,} rows, {len(trips.collect_schema())} columns"
    )
    print(f"  pickups {summary['first'][0]}  to  {summary['last'][0]}")
    print(f"  zones   {zones.height} taxi zones")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--month", default=DEFAULT_MONTH, help="year and month, e.g. 2025-01"
    )
    month = parser.parse_args().month

    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month):
        raise SystemExit(f"Month must look like 2025-01, not {month!r}.")

    print(f"Data source: {SOURCE}")
    print(f"Saving to:   {RAW_DIR}\n")

    download(trips_url(month), trips_file(month))
    download(ZONES_URL, ZONES_FILE)
    check(month)

    print("\nDone. The data is ready.")


if __name__ == "__main__":
    main()
