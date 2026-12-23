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


def _total(cols):
    """Sum that stays null when any part is missing (pl.sum_horizontal would treat a gap as zero flow)."""
    out = cols[0]
    for c in cols[1:]:
        out = out + c
    return out

from . import changepoint

START = date(2022, 1, 1)
# NY, New England, NJ and PA
REGION_BBOX = [-80.6, 39.7, -66.9, 47.5]
MAX_UPSTREAM_KM = 400
COVER = (0.75, 1.05)        # upstream gauges must drain 75-105% of the downstream catchment
MIN_DAYS = 400              # usable (ice-free, not low-flow) days for a reach to be checked
MIN_STEP_PCT = 5.0          # smaller steps (in % of the reach's typical flow) are rating-curve noise
MIN_STEP_DAYS = 120         # a calibration drift lasts months; shorter episodes are storms, droughts or ice
# reaches with a reservoir, dam release, intake or diversion between the gauges are left out:
# their flow ratio changes because of operations, not measurement
REGULATED = ("RESERVOIR", "DAM", "INTAKE", "SPILLWAY", "POWERHOUSE", "DIVERSION", "TUNNEL", "OUTLET", "LAKE", "POND")
SMOOTH_DAYS = 3
P_MAX = 0.01                # with ~100 reaches tested, about one false alarm expected at this level
ICE_MONTHS = (12, 1, 2, 3)
LOW_FLOW_QUANTILE = 0.25
BAD = ("ESTIMATED", "ICE", "EQUIP", "EQP", "BACKWATER", "BKW", "MAINT", "MNT", "MALFUNCTION", "DISCONTINUED")


def end_date() -> date:
    return date.today() - timedelta(days=7)


# ---------------------------------------------------------------- reaches

def regulated(name: str | None) -> bool:
    n = (name or "").upper().replace(".", " ")
    return any(f" {w}" in f" {n}" for w in REGULATED)


def reaches(gauges: pl.DataFrame, upstream: dict[str, list[str]]) -> list[dict]:
    """Downstream gauge + immediately upstream gauges, where the upstream ones cover most of the catchment."""
    area = dict(zip(gauges["monitoring_location_id"], gauges["drainage_area"].cast(pl.Float64)))
    names = dict(zip(gauges["monitoring_location_id"], gauges["monitoring_location_name"])) \
        if "monitoring_location_name" in gauges.columns else {}
    ups = {d: [u for u in us if u in area and u != d] for d, us in upstream.items() if d in area}
    out = []
    for d, us in ups.items():
        uset = set(us)
        # immediate: not upstream of another upstream gauge of d
        imm = [u for u in us if not any(u in set(ups.get(v, ())) for v in uset if v != u)]
        if not imm:
            continue
        cover = sum(area[u] for u in imm) / area[d]
        if COVER[0] <= cover <= COVER[1] and not any(regulated(names.get(g)) for g in [d, *imm]):
            out.append({"down": d, "up": sorted(imm), "cover": cover,
                        "areas": {g: area[g] for g in [d, *imm]}})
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
    w = w.with_columns(_total([pl.col(u) for u in r["up"]]).alias("s")).drop_nulls(["s", r["down"]])
    if w.height == 0:
        return pl.DataFrame({"date": [], "gap_cfs": []}, schema={"date": pl.Date, "gap_cfs": pl.Float64})
    low = float(w["s"].quantile(LOW_FLOW_QUANTILE))
    # Leave out the ice season (unflagged ice still distorts winter readings) and low-flow days, where a few
    # cfs of ungauged inflow or withdrawals swing the ratio a lot. What's left: a scale-free ratio, so a
    # wet season doesn't look like a step, while a gauge reading x% high does.
    w = w.filter(~pl.col("date").dt.month().is_in(ICE_MONTHS) & (pl.col("s") >= low))
    # changepoint.fit works on a column called gap_cfs; here it holds 100 x log(down / upstream sum),
    # which is close to the % difference
    return w.select("date", (100 * (pl.col(r["down"]) / pl.col("s")).log()).alias("gap_cfs")) \
            .filter(pl.col("gap_cfs").is_finite())


def screen(series: pl.DataFrame) -> dict | None:
    """Best on/off step without the bootstrap (fast), for screening every reach."""
    x = series["gap_cfs"].to_numpy().astype(float)
    if len(x) < MIN_DAYS:
        return None
    lo, hi = np.percentile(x, [1, 99])
    x = np.clip(x, lo, hi)
    idx = np.arange(len(x) + 1)
    a, b, step, base = changepoint._best_pair(x, idx[:-1], idx, MIN_STEP_DAYS)
    noise = float(np.median(np.abs(x - np.median(x))) * 1.4826)
    return {"a": a, "b": b, "step_pct": step, "days_inside": b - a, "noise_pct": noise, "n": len(x),
            "start": series["date"][a], "end": series["date"][b - 1]}


def year_spread(series: pl.DataFrame) -> float:
    """Robust spread of a reach's yearly levels (after its usual month pattern), as raw data."""
    d = series.select("date", "gap_cfs")
    x = d["gap_cfs"].to_numpy().astype(float)
    lo, hi = np.percentile(x, [1, 99])
    x = np.clip(x, lo, hi)
    months, years = d["date"].dt.month().to_numpy(), d["date"].dt.year().to_numpy()
    xm = x - np.array([np.median(x[months == m]) for m in months])
    lv = np.array([np.median(xm[years == y]) for y in np.unique(years)])
    return float(np.median(np.abs(lv - np.median(lv))) * 1.4826) if len(lv) >= 3 else float(np.std(lv))


def null_test(series: pl.DataFrame, observed: float, n: int = 200, block: int = 28, seed: int = 0,
              year_sd_floor: float = 0.0) -> float:
    """p-value for "this reach has an on-off step bigger than weather alone would make".

    The step search always finds SOME step, so the observed step is compared
    with the best steps found in simulated copies of the same reach with no
    gauge problem in it. Each copy keeps what weather does to a reach's ratio:
      - its usual month-by-month pattern,
      - year-to-year swings in its level (a wet year and a dry year differ),
        drawn afresh with the spread seen between this reach's own years,
      - day-to-day persistence: the leftover wobble resampled in 4-week blocks.
    A step has to stand out from all three to count.
    """
    d = series.select("date", "gap_cfs")
    x = d["gap_cfs"].to_numpy().astype(float)
    lo, hi = np.percentile(x, [1, 99])
    x = np.clip(x, lo, hi)
    months = d["date"].dt.month().to_numpy()
    years = d["date"].dt.year().to_numpy()
    # estimate this reach's weather patterns with its best-fitting step taken out, so a real
    # year-long step isn't mistaken for an unusually wet or dry year and used to excuse itself
    idx0 = np.arange(len(x) + 1)
    a0, b0, step0, _ = changepoint._best_pair(x, idx0[:-1], idx0, MIN_STEP_DAYS)
    x = x.copy()
    x[a0:b0] -= step0
    month_fx = {m: np.median(x[months == m]) for m in np.unique(months)}
    xm = x - np.array([month_fx[m] for m in months])
    uy = np.unique(years)
    year_fx = {y: np.median(xm[years == y]) for y in uy}
    resid = xm - np.array([year_fx[y] for y in years])
    resid = resid - np.median(resid)
    seasonal = np.array([month_fx[m] for m in months]) - np.median(x)
    lv = np.array(list(year_fx.values()))
    year_sd = float(np.median(np.abs(lv - np.median(lv))) * 1.4826) if len(lv) >= 3 else float(np.std(lv))
    # With only a few years per reach, the year-to-year swing is taken as at least what a large
    # swing looks like across the whole network (year_sd_floor: the 90th percentile). On simulated
    # weather-only copies of the real reaches, the screen then flags about 1 in 20.
    year_sd = max(year_sd, year_sd_floor)
    idx = np.arange(len(x) + 1)
    rng = np.random.default_rng(seed)
    beat = 0
    for _ in range(n):
        levels = dict(zip(uy, rng.normal(0, year_sd, len(uy))))
        xb = seasonal + np.array([levels[y] for y in years]) + changepoint._block_resample(resid, block, rng)
        _, _, step, _ = changepoint._best_pair(xb, idx[:-1], idx, MIN_STEP_DAYS)
        beat += abs(step) >= abs(observed)
    return (beat + 1) / (n + 1)


# ---------------------------------------------------------------- which gauge

def shift_inside(series: pl.DataFrame, start: date, end: date) -> float | None:
    inside = series.filter(pl.col("date").is_between(start, end))["gap_cfs"]
    outside = series.filter(~pl.col("date").is_between(start, end))["gap_cfs"]
    if inside.len() < 30 or outside.len() < 60:
        return None
    return float(inside.median() - outside.median())


def attribute(flag: dict, all_reaches: list[dict], series: dict[str, pl.DataFrame]) -> dict:
    """For each gauge in the flagged reach, how its OTHER reaches moved over the same dates.

    If gauge g reads x% high, a reach where g is the downstream end moves by about +x%, and a reach where
    g is one of the upstream gauges moves by about -x% times g's share of that reach's upstream area.
    A gauge "agrees" when its other reaches move that way by a clear amount. A gauge is named only when it
    agrees and every other gauge in the flagged reach was tested and doesn't.
    """
    start, end, step = flag["start"], flag["end"], flag["step_pct"]
    me = flag["key"]
    implied = {flag["down"]: step, **{u: -step for u in flag["up"]}}
    evidence = {}
    for g in [flag["down"], *flag["up"]]:
        rows = []
        for r in all_reaches:
            k = key(r)
            if k == me or k not in series:
                continue
            if r["down"] == g:
                expect = implied[g]
            elif g in r["up"]:
                areas = r.get("areas") or {}
                share = areas.get(g, 1.0) / max(sum(areas.get(u, 1.0) for u in r["up"]), 1e-9)
                expect = -implied[g] * share
            else:
                continue
            s = shift_inside(series[k], start, end)
            if s is not None:
                rows.append({"reach": k, "role": "down" if r["down"] == g else "up", "shift_pct": s,
                             "expected_pct": expect})
        evidence[g] = rows
    support = {}
    for g, rows in evidence.items():
        # only reaches where g's drift would show clearly can test it
        usable = [r for r in rows if abs(r["expected_pct"]) >= MIN_STEP_PCT]
        if not usable:
            support[g] = None
            continue
        agree = [np.sign(r["shift_pct"]) == np.sign(r["expected_pct"])
                 and abs(r["shift_pct"]) >= 0.5 * abs(r["expected_pct"]) for r in usable]
        support[g] = float(np.mean(agree))
    tested = {g: v for g, v in support.items() if v is not None}
    culprit = None
    if tested and len(tested) == len(support):          # every gauge could be checked
        best = max(tested, key=tested.get)
        others = [v for g, v in tested.items() if g != best]
        if tested[best] >= 0.5 and all(v < 0.5 for v in others):
            culprit = best
    return {"culprit": culprit, "confirmed": culprit is not None, "support": support,
            "not_ruled_out": [g for g, v in support.items() if v is None or v >= 0.5],
            "evidence": {g: [{**r, "shift_pct": round(r["shift_pct"], 1), "expected_pct": round(r["expected_pct"], 1)}
                             for r in rows] for g, rows in evidence.items()}}


def key(r: dict) -> str:
    return r["down"] + "<" + "+".join(r["up"])


# ---------------------------------------------------------------- run

def run(gauges: pl.DataFrame, upstream: dict[str, list[str]], daily: pl.DataFrame, n_boot: int = 300,
        top: int = 200, n_null: int = 200) -> dict:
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
    # a large year-to-year swing across all checked reaches (one faulty reach barely moves it)
    floor = float(np.percentile([year_spread(series[s["key"]]) for s in screened], 90)) if screened else 0.0
    flagged = []
    for s in big[:top]:
        p = null_test(series[s["key"]], s["step_pct"], n=n_null, year_sd_floor=floor)
        s["p_value"] = p
        if p > P_MAX:
            continue
        fit = changepoint.fit(series[s["key"]], n_boot=n_boot, min_len=MIN_STEP_DAYS)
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
        "candidates_tested": len(big[:top]),
        "year_swing_pct": floor,
        "reaches_too_small_to_test": len(screened) - len(big[:top]),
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
