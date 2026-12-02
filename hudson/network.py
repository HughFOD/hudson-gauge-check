"""The same water balance, run on every river reach in the Northeast that has gauges at both ends.

A "reach" is a downstream gauge D and the gauges immediately upstream of it,
U1..Uk (no other gauge in between), when those upstream gauges drain most of
D's catchment. On a reach like that, D's flow should stay in a steady ratio to
the sum of the upstream flows: the land in between adds a roughly constant
share. A gauge whose calibration drifts breaks that ratio for a while.

For each reach:
  1. Daily ratio r = log(D / (U1 + ... + Uk)), 3-day means to smooth travel time,
     leaving out days USGS marks as estimated or ice-affected.
  2. Fit the same on/off step model as the Hudson analysis (changepoint.py):
     the two dates that best split the ratio into "normal" and "shifted".
  3. Keep reaches with a big, long, clear step; refit those with the bootstrap
     to get 95% ranges.

Which gauge moved? Every gauge in a flagged reach also sits in other reaches
(as the downstream end of one, an upstream end of another). If D drifted, its
other reaches show the step too over the same dates; if an upstream gauge
drifted, ITS other reaches do. A gauge is named only when its other reaches
move with the step and the other gauges' reaches don't.
"""
from __future__ import annotations

from datetime import date, timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from . import changepoint

START = date(2022, 1, 1)
# NY, New England, NJ and PA
REGION_BBOX = [-80.6, 39.7, -66.9, 47.5]
MAX_UPSTREAM_KM = 400
COVER = (0.75, 1.05)        # upstream gauges must drain 75-105% of the downstream catchment
MIN_DAYS = 600              # usable days for a reach to be checked
MIN_STEP_PCT = 5.0          # smaller steps are within normal rating-curve noise
MIN_STEP_DAYS = 60
SMOOTH_DAYS = 3
BAD = ("ESTIMATED", "ICE", "EQUIP", "EQP", "BACKWATER", "BKW", "MAINT", "MNT", "MALFUNCTION", "DISCONTINUED")


def end_date() -> date:
    return date.today() - timedelta(days=7)


# ---------------------------------------------------------------- reaches

def reaches(gauges: pl.DataFrame, upstream: dict[str, list[str]]) -> list[dict]:
    """Downstream gauge + immediately upstream gauges, where the upstream ones cover most of the catchment."""
    area = dict(zip(gauges["monitoring_location_id"], gauges["drainage_area"].cast(pl.Float64)))
    ups = {d: [u for u in us if u in area and u != d] for d, us in upstream.items() if d in area}
    out = []
    for d, us in ups.items():
        uset = set(us)
        # immediate: not upstream of another upstream gauge of d
        imm = [u for u in us if not any(u in set(ups.get(v, ())) for v in uset if v != u)]
        if not imm:
            continue
        cover = sum(area[u] for u in imm) / area[d]
        if COVER[0] <= cover <= COVER[1]:
            out.append({"down": d, "up": sorted(imm), "cover": cover})
    return out


def _daily_wide(daily: pl.DataFrame, ids: set[str]) -> pl.DataFrame:
    q = pl.col("qualifier").cast(pl.Utf8).fill_null("").str.to_uppercase()
    d = (daily.filter(pl.col("monitoring_location_id").is_in(list(ids)) & pl.col("value").is_not_null()
                      & (pl.col("value") > 0) & ~q.str.contains("|".join(BAD)))
         .select("monitoring_location_id", "date", "value"))
    return d.pivot(on="monitoring_location_id", index="date", values="value").sort("date")


def reach_ratio(wide: pl.DataFrame, r: dict) -> pl.DataFrame:
    cols = [r["down"], *r["up"]]
    if not all(c in wide.columns for c in cols):
        return pl.DataFrame({"date": [], "gap_cfs": []}, schema={"date": pl.Date, "gap_cfs": pl.Float64})
    full = pl.DataFrame({"date": pl.date_range(wide["date"].min(), wide["date"].max(), eager=True)})
    w = full.join(wide.select("date", *cols), on="date", how="left")
    sm = [pl.col(c).rolling_mean(SMOOTH_DAYS, center=True, min_samples=SMOOTH_DAYS) for c in cols]
    w = w.select("date", *[s.alias(c) for s, c in zip(sm, cols)])
    ratio = (pl.col(r["down"]) / pl.sum_horizontal([pl.col(u) for u in r["up"]])).log()
    # changepoint.fit works on a column called gap_cfs; here it holds 100 x log-ratio (about % difference)
    return w.select("date", (100 * ratio).alias("gap_cfs")).drop_nulls().filter(pl.col("gap_cfs").is_finite())


def screen(series: pl.DataFrame) -> dict | None:
    """Best on/off step without the bootstrap (fast), for screening every reach."""
    x = series["gap_cfs"].to_numpy().astype(float)
    if len(x) < MIN_DAYS:
        return None
    lo, hi = np.percentile(x, [1, 99])
    x = np.clip(x, lo, hi)
    idx = np.arange(len(x) + 1)
    a, b, step, base = changepoint._best_pair(x, idx[:-1], idx, changepoint.MIN_SEGMENT_DAYS)
    noise = float(np.median(np.abs(x - np.median(x))) * 1.4826)
    return {"a": a, "b": b, "step_pct": step, "days_inside": b - a, "noise_pct": noise, "n": len(x),
            "start": series["date"][a], "end": series["date"][b - 1]}


# ---------------------------------------------------------------- which gauge

def shift_inside(series: pl.DataFrame, start: date, end: date) -> float | None:
    inside = series.filter(pl.col("date").is_between(start, end))["gap_cfs"]
    outside = series.filter(~pl.col("date").is_between(start, end))["gap_cfs"]
    if inside.len() < 30 or outside.len() < 60:
        return None
    return float(inside.median() - outside.median())


def attribute(flag: dict, all_reaches: list[dict], series: dict[str, pl.DataFrame]) -> dict:
    """For each gauge in the flagged reach, how its OTHER reaches moved over the same dates."""
    start, end, step = flag["start"], flag["end"], flag["step_pct"]
    me = flag["key"]
    evidence = {}
    for g in [flag["down"], *flag["up"]]:
        rows = []
        for r in all_reaches:
            k = key(r)
            if k == me or k not in series:
                continue
            if r["down"] == g:
                sign = 1.0                     # g drifting +x% moves this reach by +x%
            elif g in r["up"]:
                sign = -1.0                    # ...and an upstream role by about -x% x its share
            else:
                continue
            s = shift_inside(series[k], start, end)
            if s is not None:
                rows.append({"reach": k, "role": "down" if sign > 0 else "up", "shift_pct": s, "sign": sign})
        evidence[g] = rows
    # implied drift of each gauge from the flagged reach alone
    implied = {flag["down"]: step, **{u: -step for u in flag["up"]}}
    support = {}
    for g, rows in evidence.items():
        if not rows:
            support[g] = None
            continue
        # does g's other reach move in the direction g's drift would cause? (upstream roles diluted by share)
        agree = [np.sign(r["shift_pct"]) == np.sign(r["sign"] * implied[g]) and abs(r["shift_pct"]) >= MIN_STEP_PCT / 2
                 for r in rows]
        support[g] = float(np.mean(agree))
    tested = {g: v for g, v in support.items() if v is not None}
    culprit = None
    if tested:
        best = max(tested, key=tested.get)
        others = [v for g, v in tested.items() if g != best]
        if tested[best] >= 0.5 and all(v < 0.5 for v in others):
            culprit = best
    untested = [g for g, v in support.items() if v is None and g != culprit]
    return {"culprit": culprit, "confirmed": bool(culprit) and not untested, "support": support,
            "evidence": {g: [{**r, "shift_pct": round(r["shift_pct"], 1)} for r in rows] for g, rows in evidence.items()}}


def key(r: dict) -> str:
    return r["down"] + "<" + "+".join(r["up"])


# ---------------------------------------------------------------- run

def run(gauges: pl.DataFrame, upstream: dict[str, list[str]], daily: pl.DataFrame, n_boot: int = 300,
        top: int = 25) -> dict:
    rs = reaches(gauges, upstream)
    ids = {g for r in rs for g in (r["down"], *r["up"])}
    wide = _daily_wide(daily, ids)
    series, screened = {}, []
    for r in rs:
        s = reach_ratio(wide, r)
        if s.height < MIN_DAYS:
            continue
        series[key(r)] = s
        sc = screen(s)
        if sc:
            screened.append({**r, "key": key(r), **sc})
    big = [s for s in screened if abs(s["step_pct"]) >= MIN_STEP_PCT and s["days_inside"] >= MIN_STEP_DAYS
           and abs(s["step_pct"]) >= 1.0 * s["noise_pct"] / 2]
    big.sort(key=lambda s: -abs(s["step_pct"]) * np.sqrt(min(s["days_inside"], s["n"] - s["days_inside"])))
    flagged = []
    for s in big[:top]:
        fit = changepoint.fit(series[s["key"]], n_boot=n_boot)
        clear = fit["step_lo"] > 0 or fit["step_hi"] < 0
        if not clear:
            continue
        f = {**s, "start": fit["start"], "end": fit["end"], "start_lo": fit["start_lo"], "start_hi": fit["start_hi"],
             "end_lo": fit["end_lo"], "end_hi": fit["end_hi"], "step_pct": fit["step_cfs"],
             "step_lo_pct": fit["step_lo"], "step_hi_pct": fit["step_hi"], "days_inside": fit["days_inside"]}
        f["attribution"] = attribute(f, rs, series)
        flagged.append(f)
    names = dict(zip(gauges["monitoring_location_id"], gauges["monitoring_location_name"]))
    steps = np.array([s["step_pct"] for s in screened])
    return {
        "gauges_with_data": int(gauges.height),
        "reaches_found": len(rs),
        "reaches_checked": len(screened),
        "reaches_flagged": len(flagged),
        "share_reaches_steady": float(np.mean(np.abs(steps) < MIN_STEP_PCT)) if len(steps) else None,
        "median_abs_step_pct": float(np.median(np.abs(steps))) if len(steps) else None,
        "flagged": [_clean(f, names) for f in flagged],
        "screened": [{"key": s["key"], "down": s["down"], "up": s["up"], "step_pct": round(s["step_pct"], 2),
                      "days_inside": s["days_inside"], "start": str(s["start"]), "end": str(s["end"])} for s in screened],
        "names": {g: names.get(g) for g in ids},
    }


def _clean(f: dict, names: dict) -> dict:
    out = {k: (str(v) if isinstance(v, date) else v) for k, v in f.items() if k not in ("a", "b")}
    out["down_name"] = names.get(f["down"])
    out["up_names"] = [names.get(u) for u in f["up"]]
    return out


def plot_map(gauges: pl.DataFrame, result: dict, path, highlight: str | None = None):
    lon = dict(zip(gauges["monitoring_location_id"], gauges["lon"]))
    lat = dict(zip(gauges["monitoring_location_id"], gauges["lat"]))
    fig, ax = plt.subplots(figsize=(9, 7.5))
    for s in result["screened"]:
        for u in s["up"]:
            if s["down"] in lon and u in lon:
                ax.plot([lon[u], lon[s["down"]]], [lat[u], lat[s["down"]]], color="#a0aec0", lw=0.6, zorder=1)
    checked = {g for s in result["screened"] for g in (s["down"], *s["up"])}
    xs = [lon[g] for g in checked if g in lon]
    ys = [lat[g] for g in checked if g in lat]
    ax.scatter(xs, ys, s=6, color="#4a5568", zorder=2, label=f"{len(checked)} gauges in a checked reach")
    for f in result["flagged"]:
        c = "#c05621"
        for u in f["up"]:
            if f["down"] in lon and u in lon:
                ax.plot([lon[u], lon[f["down"]]], [lat[u], lat[f["down"]]], color=c, lw=2.2, zorder=3)
        g = f["attribution"]["culprit"]
        if g and g in lon:
            ax.scatter([lon[g]], [lat[g]], s=60, facecolor="none", edgecolor=c, lw=1.8, zorder=4)
    ax.plot([], [], color="#c05621", lw=2.2, label="Reach with a clear step (circle: gauge that moved)")
    if highlight and highlight in lon:
        ax.annotate("Green Island", (lon[highlight], lat[highlight]), xytext=(10, -14), textcoords="offset points",
                    fontsize=8)
    ax.set_aspect(1 / np.cos(np.radians(43)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("River reaches checked across the Northeast")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
