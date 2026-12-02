"""Which gauge drifted? Check each one against independent gauges upstream.

The balance only says the three gauges disagree. To find which one is off,
compare each with gauges that are not part of the balance:

    upper Hudson at Waterford  vs  Hudson at Fort Edward + Batten Kill + Hoosic River
    Mohawk at Cohoes           vs  Mohawk at Schenectady
    Green Island               vs  all four of those added together

Each ratio is never exactly 1 (some land drains in between, and the canal
takes water around Cohoes in summer), but a gauge that reads correctly keeps
a steady ratio to its neighbours. A gauge that drifts changes its ratio when
it drifts, while the others stay put.

The test: the median daily log-ratio inside the offset period minus outside
it, with a 95% range from resampling whole months (days within a month are
not independent).
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl


def _total(cols):
    """Sum that stays null when any part is missing (pl.sum_horizontal would treat a gap as zero flow)."""
    out = cols[0]
    for c in cols[1:]:
        out = out + c
    return out

from . import config

# Independent USGS discharge gauges upstream of the three balance gauges.
NEIGHBOURS = {
    "fort_edward": {"id": "USGS-01327750", "name": "Hudson River at Fort Edward"},
    "batten_kill": {"id": "USGS-01329490", "name": "Batten Kill below Mill at Battenville"},
    "hoosic": {"id": "USGS-01334500", "name": "Hoosic River near Eagle Bridge"},
    "schenectady": {"id": "USGS-01354500", "name": "Mohawk River at Freemans Bridge, Schenectady"},
}
UPPER = ["fort_edward", "batten_kill", "hoosic"]
TESTS = {  # gauge -> neighbours it is compared with
    "upper_hudson": UPPER,
    "mohawk": ["schenectady"],
    "green_island": UPPER + ["schenectady"],
}
NAMES = {"upper_hudson": "Upper Hudson", "mohawk": "Mohawk at Cohoes", "green_island": "Green Island"}
MIN_READINGS_PER_DAY = 60          # of 96 possible 15-minute readings


def daily_means(raw: pl.DataFrame, names: dict[str, str]) -> pl.DataFrame:
    """Daily mean flow (New York days) per gauge, from raw USGS readings.

    names: USGS id -> column name. Readings USGS marks as estimated, iced or
    affected by equipment problems are left out.
    """
    if raw.height == 0:
        return pl.DataFrame({"date": []}, schema={"date": pl.Date})
    bad = pl.lit(False)
    if "qualifier" in raw.columns:
        q = pl.col("qualifier").cast(pl.Utf8).fill_null("").str.to_uppercase()
        bad = q.str.contains("|".join(config.BAD_QUALIFIERS + ("ESTIMATED",)))
    d = (raw.filter(pl.col("monitoring_location_id").is_in(list(names)) & pl.col("value").is_not_null() & ~bad)
         .with_columns(pl.col("monitoring_location_id").replace_strict(names).alias("g"),
                       pl.col("time").dt.convert_time_zone("America/New_York").dt.date().alias("date"))
         .unique(["g", "time"])
         .group_by("g", "date").agg(pl.col("value").mean().alias("q"), pl.len().alias("n"))
         .filter(pl.col("n") >= MIN_READINGS_PER_DAY))
    return d.pivot(on="g", index="date", values="q").sort("date")


def ratios(daily: pl.DataFrame) -> pl.DataFrame:
    """Daily log-ratio of each balance gauge to the sum of its neighbours."""
    exprs = []
    for g, nb in TESTS.items():
        if g in daily.columns and all(n in daily.columns for n in nb):
            ratio = pl.col(g) / _total([pl.col(n) for n in nb])
            exprs.append(pl.when((ratio > 0) & ratio.is_finite()).then(ratio.log()).alias(g))   # zero readings carry no ratio
    return daily.select("date", *exprs)


def compare(r: pl.DataFrame, start: date, end: date, n_boot: int = 2000, seed: int = 0) -> list[dict]:
    """Change in each gauge's ratio to its neighbours inside [start, end] vs outside."""
    rng = np.random.default_rng(seed)
    r = r.with_columns(pl.col("date").is_between(start, end).alias("inside"),
                       pl.col("date").dt.truncate("1mo").alias("month"))
    out = []
    for g in [c for c in TESTS if c in r.columns]:
        d = r.select("month", "inside", g).drop_nulls().filter(pl.col(g).is_finite())
        groups = {}
        for flag in (True, False):
            part = d.filter(pl.col("inside") == flag)
            groups[flag] = [m[g].to_numpy() for _, m in part.group_by("month", maintain_order=True)]
        if len(groups[True]) < 3 or len(groups[False]) < 3:
            continue
        cat = {k: np.concatenate(v) for k, v in groups.items()}
        diff = np.median(cat[True]) - np.median(cat[False])
        boots = np.empty(n_boot)
        for i in range(n_boot):
            s = {k: np.concatenate([v[j] for j in rng.integers(0, len(v), len(v))]) for k, v in groups.items()}
            boots[i] = np.median(s[True]) - np.median(s[False])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        pct = lambda x: 100 * (np.exp(x) - 1)  # noqa: E731
        out.append({"site": g, "neighbours": TESTS[g], "change_pct": float(pct(diff)),
                    "change_lo_pct": float(pct(lo)), "change_hi_pct": float(pct(hi)),
                    "days_inside": int(cat[True].size), "days_outside": int(cat[False].size),
                    "clear": bool(lo > 0 or hi < 0)})
    return out


def verdict(results: list[dict]) -> dict | None:
    """The gauge whose ratio moved most, if its move is clear and clearly the largest."""
    clear = sorted([r for r in results if r["clear"]], key=lambda r: -abs(r["change_pct"]))
    if not clear:
        return None
    top = clear[0]
    others = [r for r in results if r["site"] != top["site"]]
    # Green Island is compared with the same neighbours as the other two put together, so a drift
    # at either inflow gauge would not move Green Island's ratio. A clear Green Island move with
    # smaller inflow moves points at Green Island.
    if all(abs(o["change_pct"]) < abs(top["change_pct"]) / 2 for o in others):
        return {"site": top["site"], "change_pct": top["change_pct"]}
    return None


def monthly(r: pl.DataFrame, start: date, end: date) -> pl.DataFrame:
    """Monthly median ratio of each gauge, as % above its own normal (outside the offset)."""
    m = r.group_by(pl.col("date").dt.truncate("1mo").alias("month")).agg(
        [pl.col(g).median() for g in TESTS if g in r.columns] + [pl.len().alias("days")]).sort("month")
    out = r.filter(~pl.col("date").is_between(start, end))
    return m.with_columns([(100 * ((pl.col(g) - out[g].median()).exp() - 1)).alias(g)
                           for g in TESTS if g in r.columns])


def plot(m: pl.DataFrame, start: date, end: date, path: Path):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.axvspan(start, end, color="#fbd38d", alpha=0.45, lw=0, label="Offset period (fitted)")
    m = m.filter(pl.col("days") >= 15)   # winter months with few ice-free days are too noisy to show
    colors = {"green_island": "#c05621", "upper_hudson": "#2b6cb0", "mohawk": "#718096"}
    for g, c in colors.items():
        if g in m.columns:
            ax.plot(m["month"], m[g], color=c, lw=2 if g == "green_island" else 1.4,
                    marker="o", ms=3, label=f"{NAMES[g]} vs gauges upstream")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(-40, 60)
    ax.set_ylabel("% above its usual ratio")
    ax.set_title("Each gauge compared with independent gauges upstream, by month")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(main_raw: pl.DataFrame, neighbour_raw: pl.DataFrame, start: date, end: date, out: Path) -> dict:
    names = {v["id"]: k for k, v in config.SITES.items()} | {v["id"]: k for k, v in NEIGHBOURS.items()}
    raw = pl.concat([x for x in (main_raw, neighbour_raw) if x.height], how="diagonal_relaxed")
    daily = daily_means(raw, names)
    r = ratios(daily)
    res = compare(r, start, end)
    m = monthly(r, start, end) if res else pl.DataFrame()
    if res:
        plot(m, start, end, out / "neighbours.png")
    return {"tests": res, "verdict": verdict(res),
            "neighbour_gauges": {k: v["id"].replace("USGS-", "") for k, v in NEIGHBOURS.items()},
            "recent_months": m.tail(6).with_columns(pl.col("month").cast(pl.Utf8)).to_dicts() if m.height else []}
