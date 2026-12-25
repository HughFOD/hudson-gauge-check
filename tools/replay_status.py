"""How often would the weekly check have caught the long offset, and how often would it raise a false alarm?

The rule, written down before the first run:
- Weeks are calendar weeks (Monday to Sunday), so they never overlap. A week needs 3 usable days.
- The trigger is the live check itself (live.status), with the same usual range the website uses.
- Offset weeks lie fully inside the fitted offset. Weeks that cross its start or end are left out.
- Weeks in later months above 1,000 cfs (investigate.later_episodes) are counted separately.
- The usual range comes from the same data that is replayed, so the rates are in-sample and a little flattering.

Prints the counts; the website does not use them. Run on your own computer after daily_update.py.
"""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hudson import investigate, live, website  # noqa: E402


def replay(daily: pl.DataFrame, start: date, end: date, spells: list[dict]) -> dict:
    normal = daily.filter(~pl.col("date").is_between(start, end))
    months = set()
    for s in spells:
        m, last = date.fromisoformat(s["start"]), date.fromisoformat(s["end"])
        while m <= last:
            months.add((m.year, m.month))
            m = (m + timedelta(days=32)).replace(day=1)
    counts = {k: {"weeks": 0, "high": 0, "low": 0} for k in ("offset", "later_spells", "other")}
    weeks = daily.with_columns(pl.col("date").dt.truncate("1w").alias("week"))
    for (monday,), w in weeks.group_by("week", maintain_order=True):
        sunday = monday + timedelta(days=6)
        if start <= monday and sunday <= end:
            kind = "offset"
        elif sunday < start or monday > end:
            mid = monday + timedelta(days=3)
            kind = "later_spells" if (mid.year, mid.month) in months else "other"
        else:
            continue
        state = live.status(w, normal, today=sunday + timedelta(days=1))["state"]
        if state == "unknown":
            continue
        counts[kind]["weeks"] += 1
        if state in ("high", "low"):
            counts[kind][state] += 1
    return counts


if __name__ == "__main__":
    run = website.latest_run(Path("output"))
    inv = json.loads((run / "investigation.json").read_text())
    cp = inv["changepoint"]
    daily = investigate.daily_gap(pl.read_parquet(run / "flow_balance.parquet"))
    res = replay(daily, date.fromisoformat(cp["start"]), date.fromisoformat(cp["end"]), inv["later_episodes"])
    print(json.dumps({"in_sample": True, **res}))
