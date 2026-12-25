"""Refresh the website with the latest data. Run by GitHub Actions once a day.

Downloads USGS readings and rainfall from January 2022 up to a week ago (the
rainfall archive runs a few days behind, and USGS revises its newest readings
for several days), reruns the analysis and the investigation, and rebuilds
docs/index.html. The design of the page does not change, only the numbers.

Then the live part (hudson/live.py): the newest provisional readings, a check
of whether the balance is closing this week, and a 12-hour forecast for Green
Island that is logged to docs/forecast_log.csv before the outcome is known.
"""
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

START = date(2022, 1, 1)
LAG_DAYS = 7
MIN_ROWS_PER_YEAR = 1000   # a full year has about 35,000; Green Island's 2-hourly 2024 has about 4,400
LIVE_FAILED = Path("output/live_failed")   # tells the workflow to publish, then mark the run failed


def missing_years(readings, end: date) -> list[str]:
    """Completed years in which a gauge has (almost) no flow readings: a failed download, not a quiet river."""
    import polars as pl

    from hudson import config

    flow = readings.filter(pl.col("param") == config.FLOW)
    n = {(r["site"], r["y"]): r["n"] for r in
         flow.group_by("site", pl.col("time").dt.year().alias("y")).agg(pl.len().alias("n")).to_dicts()}
    return [f"{site} {y}" for site in config.SITES for y in range(START.year, end.year)
            if n.get((site, y), 0) < MIN_ROWS_PER_YEAR]


def live_update(run_dir: Path, end: date) -> None:
    import json

    import polars as pl

    from hudson import investigate, live, weather

    inv = json.loads((run_dir / "investigation.json").read_text())
    daily = investigate.daily_gap(pl.read_parquet(run_dir / "flow_balance.parquet"))
    cp = inv.get("changepoint")
    normal = daily.filter(~pl.col("date").is_between(date.fromisoformat(cp["start"]), date.fromisoformat(cp["end"]))) if cp else daily
    try:
        rain = weather.fetch_rain(START, end, Path("data/raw"))
    except Exception as exc:
        print(f"! Rain history unavailable ({exc})")
        rain = None
    res = live.run(run_dir, Path("data"), Path("docs"), rain, normal)
    print("Live:", res["status"].get("headline"), "|", res["latest"], flush=True)


if __name__ == "__main__":
    end = datetime.now(ZoneInfo("America/New_York")).date() - timedelta(days=LAG_DAYS)
    args = ["--start", START.isoformat(), "--end", end.isoformat()]
    print(f"Updating with data from {START} to {end}", flush=True)
    for cmd in (["analyze", *args], ["investigate", *args]):
        subprocess.check_call([sys.executable, "run.py", *cmd])
    run_dir = Path("output") / f"{START}_{end}"
    # Never publish an "updated" page from stale data: if the downloads came back short
    # (a USGS outage, say), fail the run so the page keeps yesterday's version.
    import polars as pl

    newest = pl.read_parquet(run_dir / "flow_balance.parquet")["time"].max()
    if newest is None or newest.date() < end - timedelta(days=3):
        sys.exit(f"Newest balanced reading is {newest}, but the run should reach {end}. Not publishing.")
    gaps = missing_years(pl.read_parquet(run_dir / "readings_flagged.parquet"), end)
    if gaps:
        sys.exit(f"Flow readings are missing for: {', '.join(gaps)}. Not publishing.")
    LIVE_FAILED.unlink(missing_ok=True)
    try:
        live_update(run_dir, end)
    except Exception as exc:  # the page still updates without the live part
        print(f"! Live section failed ({type(exc).__name__}: {exc})", flush=True)
        (run_dir / "live.json").unlink(missing_ok=True)
        LIVE_FAILED.write_text(f"{type(exc).__name__}: {exc}")
    from hudson import website
    print("Website:", website.build(Path(".")))
