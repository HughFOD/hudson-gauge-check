"""Why doesn't the flow balance close? Three tests.

1. Canal test. During the navigation season, part of the Mohawk is diverted
   around the Cohoes gauge through the Waterford Flight of locks and enters
   the Hudson between the upstream gauges and Green Island (NYPA's Crescent
   relicensing documents note that Cohoes flow statistics exclude it). If
   that diversion explained the gap, the gap in cfs would step up when the
   canal opens and down when it closes.

2. Month-by-month gap in cfs. A gap that appears and disappears abruptly,
   unrelated to season or flow, points at a measurement problem rather than
   anything physical in the river.

3. Calibration check. USGS crews measure each river by hand several times a
   year; the gauge's continuous record is built from a rating curve fitted
   to those visits. Comparing each hand measurement with what the gauge
   reported that day shows which gauge drifted, and when.

4. Change points (changepoint.py): fitted start and end dates of the offset
   and its size, each with a 95% range.

5. Neighbour gauges (attribution.py): each gauge against independent gauges
   upstream, to see which one moved.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from . import config
from .balance import col

# NYS Canal Corporation navigation seasons (opening 7 am, closing evening).
# Sources: canals.ny.gov notices and announcements for each year.
CANAL_SEASONS = {
    2022: ("2022-05-20", "2022-10-12"),
    2023: ("2023-05-19", "2023-10-11"),
    2024: ("2024-05-17", "2024-10-16"),
    2025: ("2025-05-16", "2025-11-03"),
    2026: ("2026-05-15", "2026-10-14"),  # scheduled dates (NYS Canal Corporation notice)
}


def daily_gap(balance: pl.DataFrame) -> pl.DataFrame:
    out = col(config.OUTFLOW)
    d = (balance.filter(~pl.col("incomplete"))
         .group_by(pl.col("time").dt.date().alias("date"))
         .agg(pl.col(out).mean().alias("outflow_cfs"), pl.col("predicted_cfs").mean().alias("inflow_cfs"),
              pl.len().alias("hours"))
         .filter(pl.col("hours") >= 20)
         .with_columns((pl.col("outflow_cfs") - pl.col("inflow_cfs")).alias("gap_cfs"))
         .with_columns((100 * pl.col("gap_cfs") / pl.col("outflow_cfs")).alias("gap_pct"))
         .sort("date"))

    def in_season(x: date) -> bool:
        s = CANAL_SEASONS.get(x.year)
        if not s:          # season dates not entered yet: unknown, left out of the canal test
            return None
        return date.fromisoformat(s[0]) <= x <= date.fromisoformat(s[1])

    return d.with_columns(pl.col("date").map_elements(in_season, return_dtype=pl.Boolean).alias("canal_open"))


def canal_test(daily: pl.DataFrame) -> dict:
    missing = sorted({d.year for d in daily["date"]} - set(CANAL_SEASONS))
    if missing:
        print(f"! Canal season dates missing for {missing}: those days are left out of the canal test. "
              "Add them to CANAL_SEASONS.")
    daily = daily.drop_nulls("canal_open")
    by_state = (daily.group_by("canal_open").agg(
        pl.len().alias("days"), pl.col("gap_cfs").median().alias("median_gap_cfs"),
        pl.col("gap_pct").median().alias("median_gap_pct"),
        pl.col("outflow_cfs").median().alias("median_outflow_cfs")).sort("canal_open"))
    events = []
    for y, (o, c) in CANAL_SEASONS.items():
        for kind, day in (("opens", o), ("closes", c)):
            D = date.fromisoformat(day)
            before = daily.filter(pl.col("date").is_between(D - timedelta(days=14), D - timedelta(days=1)))
            after = daily.filter(pl.col("date").is_between(D + timedelta(days=1), D + timedelta(days=14)))
            if before.height >= 7 and after.height >= 7:
                events.append({"year": y, "event": kind, "date": day,
                               "gap_before_cfs": float(before["gap_cfs"].median()),
                               "gap_after_cfs": float(after["gap_cfs"].median())})
    ev = pl.DataFrame(events) if events else pl.DataFrame()
    if ev.height:
        ev = ev.with_columns((pl.col("gap_after_cfs") - pl.col("gap_before_cfs")).alias("change_cfs"))
    rows = {r["canal_open"]: r for r in by_state.to_dicts()}
    open_, closed = rows.get(True, {}), rows.get(False, {})
    diff = (open_.get("median_gap_cfs") or 0) - (closed.get("median_gap_cfs") or 0)
    # The canal explains the gap only if open-season gap is clearly larger AND
    # the gap rises at openings and falls at closings.
    consistent = 0
    if ev.height:
        consistent = int(((ev["event"] == "opens") & (ev["change_cfs"] > 0)).sum()
                         + ((ev["event"] == "closes") & (ev["change_cfs"] < 0)).sum())
    # uncertainty of open-minus-closed: resample whole months (days within a month aren't independent)
    rng = np.random.default_rng(0)
    m = daily.with_columns(pl.col("date").dt.truncate("1mo").alias("_m"))
    groups = {flag: [g["gap_cfs"].to_numpy() for _, g in m.filter(pl.col("canal_open") == flag).group_by("_m")]
              for flag in (True, False)}
    diff_lo = diff_hi = None
    if all(len(v) >= 3 for v in groups.values()):
        boots = []
        for _ in range(1000):
            med = {f: np.median(np.concatenate([v[i] for i in rng.integers(0, len(v), len(v))])) for f, v in groups.items()}
            boots.append(med[True] - med[False])
        diff_lo, diff_hi = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
    return {"by_state": by_state, "events": ev, "open_minus_closed_cfs": diff,
            "open_minus_closed_lo": diff_lo, "open_minus_closed_hi": diff_hi,
            "events_consistent": consistent, "events_total": ev.height,
            "supported": bool(diff > 300 and ev.height and consistent / ev.height >= 0.75)}


def monthly_gap(daily: pl.DataFrame) -> pl.DataFrame:
    return (daily.group_by(pl.col("date").dt.truncate("1mo").alias("month"))
            .agg(pl.col("gap_cfs").median().alias("median_gap_cfs"),
                 pl.col("gap_pct").median().alias("median_gap_pct"), pl.len().alias("days"))
            .sort("month"))


def offset_periods(monthly: pl.DataFrame, threshold_cfs: float = 1000, min_months: int = 4,
                   max_break: int = 3) -> list[dict]:
    """Stretches of months whose median gap is above `threshold_cfs`.

    Up to `max_break` quieter months inside a stretch don't end it: a
    calibration offset shows less at low flow, so it can dip under the
    threshold in summer without having gone away.
    """
    idx = lambda d: d.year * 12 + d.month  # noqa: E731
    high = [r for r in monthly.filter(pl.col("days") >= 10).sort("month").to_dicts()
            if r["median_gap_cfs"] > threshold_cfs]
    runs, cur = [], []
    for r in high:
        if cur and idx(r["month"]) - idx(cur[-1]["month"]) > max_break + 1:
            runs.append(cur); cur = []
        cur.append(r)
    if cur:
        runs.append(cur)
    return [{"start": r[0]["month"], "end": r[-1]["month"],
             "months": idx(r[-1]["month"]) - idx(r[0]["month"]) + 1,
             "median_gap_cfs": float(np.median([x["median_gap_cfs"] for x in r]))}
            for r in runs if idx(r[-1]["month"]) - idx(r[0]["month"]) + 1 >= min_months]


def calibration_check(readings: pl.DataFrame, measurements: pl.DataFrame,
                      tolerance: str = "1h") -> pl.DataFrame:
    """Each hand measurement vs. what the gauge reported at the time.

    `measurements`: columns monitoring_location_id, time, value (cfs).
    The USGS API gives most measurements as a date only (midnight UTC). Those
    are compared with the gauge's mean flow over that day: a reading at
    midnight would be hours away from the visit, and flow below the dams
    swings by thousands of cfs within a day. Measurements with a real time
    of day are compared with the nearest reading.
    Returns one row per measurement with the percent difference
    (gauge minus hand measurement, relative to the hand measurement).
    """
    site_map = {v["id"]: k for k, v in config.SITES.items()}
    m = (measurements.with_columns(
            pl.col("monitoring_location_id").replace_strict(site_map, default=None).alias("site"),
            pl.col("time").cast(pl.Datetime("us", "UTC")), pl.col("value").cast(pl.Float64))
         .drop_nulls(["site", "value"]).filter(pl.col("value") > 0)
         .select("site", "time", pl.col("value").alias("measured_cfs"))
         .unique().sort("site", "time"))
    date_only = (pl.col("time").dt.hour() == 0) & (pl.col("time").dt.minute() == 0)
    g = (readings.filter(pl.col("param") == config.FLOW).drop_nulls("value")
         .select("site", "time", pl.col("value").alias("gauge_cfs"), "bad").sort("site", "time"))

    timed = m.filter(~date_only).join_asof(g, on="time", by="site", strategy="nearest",
                                           tolerance=tolerance, check_sortedness=False)
    day = (g.filter(~pl.col("bad")).group_by("site", pl.col("time").dt.date().alias("d"))
           .agg(pl.col("gauge_cfs").mean(), pl.len().alias("n")).filter(pl.col("n") >= 48)
           .with_columns(pl.lit(False).alias("bad")).drop("n"))
    dated = (m.filter(date_only).with_columns(pl.col("time").dt.date().alias("d"))
             .join(day, on=["site", "d"], how="left").drop("d"))
    return (pl.concat([timed, dated], how="diagonal_relaxed").drop_nulls("gauge_cfs")
            .with_columns((100 * (pl.col("gauge_cfs") - pl.col("measured_cfs")) / pl.col("measured_cfs"))
                          .alias("gauge_error_pct"))
            .sort("site", "time"))


def calibration_summary(cal: pl.DataFrame, periods: list[dict]) -> pl.DataFrame:
    """Median gauge error per site, inside vs. outside the suspect periods (start and end dates inclusive)."""
    if cal.height == 0:
        return pl.DataFrame()
    inside = pl.lit(False)
    for p in periods:
        inside = inside | pl.col("time").dt.date().is_between(p["start"], p["end"])
    return (cal.with_columns(inside.alias("in_offset_period"))
            .group_by("site", "in_offset_period")
            .agg(pl.len().alias("measurements"), pl.col("gauge_error_pct").median().alias("median_error_pct"))
            .sort("site", "in_offset_period"))


def later_episodes(monthly: pl.DataFrame, after: date, threshold_cfs: float = 1000) -> list[dict]:
    """Runs of consecutive months after `after` whose median gap is above the threshold again."""
    idx = lambda d: d.year * 12 + d.month  # noqa: E731
    high = [r["month"] for r in monthly.filter((pl.col("days") >= 10) & (pl.col("month") > after)
                                               & (pl.col("median_gap_cfs") > threshold_cfs)).sort("month").to_dicts()]
    runs: list[list[date]] = []
    for m in high:
        if runs and idx(m) - idx(runs[-1][-1]) == 1:
            runs[-1].append(m)
        else:
            runs.append([m])
    return [{"start": str(r[0]), "end": str(r[-1]), "months": len(r)} for r in runs]


def plot_monthly(monthly: pl.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    m = monthly.filter(pl.col("days") >= 10)
    for y, (o, c) in CANAL_SEASONS.items():
        ax.axvspan(date.fromisoformat(o), date.fromisoformat(c), color="#bee3f8", alpha=0.5, lw=0,
                   label="Canal navigation season" if y == min(CANAL_SEASONS) else None)
    colors = ["#c05621" if v > 1000 else "#718096" for v in m["median_gap_cfs"]]
    ax.bar(m["month"], m["median_gap_cfs"], width=24, color=colors, align="edge")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("Median daily gap (cfs)")
    ax.set_title("Green Island minus upstream gauges, by month")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(balance: pl.DataFrame, readings: pl.DataFrame, measurements: pl.DataFrame | None, out: Path,
        main_raw: pl.DataFrame | None = None, neighbour_raw: pl.DataFrame | None = None) -> dict:
    from . import attribution, changepoint

    out.mkdir(parents=True, exist_ok=True)
    daily = daily_gap(balance)
    monthly = monthly_gap(daily)
    periods = offset_periods(monthly)
    plot_monthly(monthly, out / "monthly_gap.png")

    # fitted start and end of the offset, with 95% ranges
    cp = changepoint.fit(daily) if daily.height >= 4 * changepoint.MIN_SEGMENT_DAYS else None
    # the canal test leaves out the offset year: it would otherwise inflate the closed-season gap
    canal = canal_test(daily.filter(~pl.col("date").is_between(cp["start"], cp["end"])) if cp else daily)
    suspect = [{"start": cp["start"], "end": cp["end"]}] if cp else \
              [{"start": p["start"], "end": (p["end"].replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)}
               for p in periods]

    cal = calibration_check(readings, measurements) if measurements is not None and measurements.height else pl.DataFrame()
    cal_sum = calibration_summary(cal, suspect)
    if cal.height:
        cal.write_csv(out / "calibration_check.csv")

    neighbours = None
    if cp and main_raw is not None and neighbour_raw is not None and neighbour_raw.height:
        neighbours = attribution.run(main_raw, neighbour_raw, cp["start"], cp["end"], out)

    s = {r["canal_open"]: r for r in canal["by_state"].to_dicts()}
    result = {
        "canal_supported": canal["supported"],
        "canal_excludes_offset": bool(cp),
        "canal_diff_cfs": canal["open_minus_closed_cfs"],
        "canal_diff_lo": canal["open_minus_closed_lo"], "canal_diff_hi": canal["open_minus_closed_hi"],
        "gap_open_cfs": s.get(True, {}).get("median_gap_cfs"),
        "gap_closed_cfs": s.get(False, {}).get("median_gap_cfs"),
        "pct_open": s.get(True, {}).get("median_gap_pct"),
        "pct_closed": s.get(False, {}).get("median_gap_pct"),
        "flow_open_cfs": s.get(True, {}).get("median_outflow_cfs"),
        "flow_closed_cfs": s.get(False, {}).get("median_outflow_cfs"),
        "events_consistent": canal["events_consistent"], "events_total": canal["events_total"],
        "offset_periods": [{**p, "start": str(p["start"]), "end": str(p["end"])} for p in periods],
        "changepoint": {k: (str(v) if isinstance(v, date) else v) for k, v in cp.items()} if cp else None,
        "later_episodes": later_episodes(monthly, cp["end"]) if cp else [],
        "neighbours": neighbours,
        "calibration": cal_sum.to_dicts() if cal_sum.height else [],
        "calibration_points": ([{"site": r["site"], "date": str(r["time"].date()), "measured_cfs": r["measured_cfs"],
                                 "gauge_cfs": r["gauge_cfs"], "error_pct": r["gauge_error_pct"]}
                                for r in cal.to_dicts()] if cal.height else []),
        "n_measurements": cal.height,
    }
    (out / "investigation.json").write_text(json.dumps(result, indent=2, default=str))
    return result
