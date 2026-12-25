"""Live parts of the website: today's 12-hour forecast, its running track record,
and a "status today" check of whether the balance is closing.

Run once a day by daily_update.py, after the main analysis:

1. Download the last three weeks of flow at the three gauges (provisional
   USGS data, minutes old) and recent rainfall (Open-Meteo forecast API).
2. Train the forecast model on the full history, then forecast Green Island
   12 hours after the latest complete hour of data. The forecast is written to
   docs/forecast_log.csv BEFORE the outcome is known.
3. Fill in the actual flow for earlier forecasts whose time has come, so the
   track record is built only from forecasts made in advance.
4. Compare the last 7 days' gap with its usual range (days outside the
   offset year), and write a one-line status.

Both parts refuse old readings. Ice can silence a gauge for days, and without an
age limit the newest usable reading could be a week old and still be treated as today's.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import balance, clean, config, features, fetch, forecast

HORIZON = 12
RECENT_DAYS = 21
MAX_AGE_HOURS = 6        # no forecast from readings older than this
MIN_STATUS_DAYS = 3     # usable days needed in the last 7 to judge the week
LOG_COLUMNS = ["issued_utc", "valid_utc", "forecast_cfs", "lo_cfs", "hi_cfs", "persistence_cfs", "actual_cfs"]
FORECAST_RAIN_URL = "https://api.open-meteo.com/v1/forecast"


# ---------------------------------------------------------------- data

def recent_hourly(cache_dir: Path, days: int = RECENT_DAYS) -> pl.DataFrame:
    """Hourly flow at the three gauges for the last `days` days, cleaned like the history."""
    today = date.today()
    pieces = []
    for s in config.SITES.values():
        df = fetch.fetch_one(s["id"], "00060", today - timedelta(days=days), today + timedelta(days=1), cache_dir)
        if df.height:
            pieces.append(df)
    if not pieces:
        return pl.DataFrame()
    raw = pl.concat(pieces, how="vertical_relaxed")
    return clean.to_hourly(clean.clean(raw)["readings"])


def recent_rain(days: int = RECENT_DAYS, now: datetime | None = None, responses: dict | None = None) -> pl.DataFrame | None:
    """Hourly basin-average rain for recent days from the Open-Meteo forecast API (past hours only).

    `responses` ("basin|lat,lon" -> the API's "hourly" block) skips the download; used by the tests.
    """
    now = now or datetime.now(timezone.utc)
    if responses is None:
        import requests

        responses = {}
        for basin, points in config.RAIN_POINTS.items():
            for lat, lon in points:
                r = requests.get(FORECAST_RAIN_URL, params={
                    "latitude": lat, "longitude": lon, "hourly": "precipitation",
                    "past_days": days, "forecast_days": 1, "timezone": "UTC"}, timeout=60)
                r.raise_for_status()
                responses[f"{basin}|{lat},{lon}"] = r.json()["hourly"]
    out = None
    for basin in config.RAIN_POINTS:
        frames = [pl.DataFrame({"time": h["time"], "rain_mm": h["precipitation"]},
                               schema={"time": pl.Utf8, "rain_mm": pl.Float64})
                  for k, h in responses.items() if k.split("|")[0] == basin]
        if not frames:
            continue
        avg = (pl.concat(frames)
               .with_columns(pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M").dt.replace_time_zone("UTC"))
               .filter(pl.col("time") <= now)                       # observed hours only, no forecast rain
               .group_by("time").agg(pl.col("rain_mm").mean().alias(f"rain_{basin}")))
        out = avg if out is None else out.join(avg, on="time", how="full", coalesce=True)
    return out.sort("time") if out is not None else None


def combine(history: pl.DataFrame, recent: pl.DataFrame) -> pl.DataFrame:
    """History up to its last hour, then recent data after it, on one continuous hourly grid."""
    if recent.height == 0:
        return history
    cut = history["time"].max()
    cols = [c for c in history.columns if c in recent.columns]
    joined = pl.concat([history, recent.filter(pl.col("time") > cut).select(cols)], how="diagonal_relaxed").sort("time")
    grid = pl.DataFrame({"time": pl.datetime_range(joined["time"].min(), joined["time"].max(), "1h", eager=True)})
    return grid.join(joined, on="time", how="left")


# ---------------------------------------------------------------- forecast

def make_forecast(hourly: pl.DataFrame, lags: dict, history_end: datetime,
                  now: datetime | None = None) -> dict | None:
    """Train on rows whose outcome is in the history, forecast from the latest complete hour.

    Returns None if that hour is more than MAX_AGE_HOURS old: the forecast would be for a
    time that is close or already past, and would not be a real forecast.
    """
    now = now or datetime.now(timezone.utc)
    df = features.build(hourly, lags, HORIZON)
    names = features.feature_names(df)
    train = df.filter((pl.col("time") <= history_end - timedelta(hours=HORIZON))
                      & pl.col("y").is_not_null() & pl.col("persist").is_not_null())
    # forecast from the latest hour when all three gauges have reported, so a gauge that
    # hasn't sent its newest reading yet can't drag the forecast down
    complete = hourly.select("time", pl.all_horizontal(
        [pl.col(balance.col(s)).is_not_null() for s in config.SITES]).alias("complete"))
    df = df.join(complete, on="time", how="left")
    ready = df.filter(pl.col("complete") & pl.col("persist").is_not_null() & pl.col("phys_raw").is_not_null())
    if train.height < 24 * 200 or ready.height == 0:
        return None
    newest = hourly.drop_nulls(balance.col(config.OUTFLOW))["time"].max()
    ready = ready.filter(pl.col("time") < newest)   # the newest hour may still be filling up
    if ready.height == 0:
        return None
    now_row = ready.tail(1)
    if now - now_row["time"][0] > timedelta(hours=MAX_AGE_HOURS):
        print(f"! No forecast: the latest complete hour is {now_row['time'][0]}")
        return None
    res = forecast._fit_predict(train, now_row, names, HORIZON).preds.row(0, named=True)
    t0 = now_row["time"][0]
    return {"issued_utc": t0.strftime("%Y-%m-%dT%H:%MZ"),
            "valid_utc": (t0 + timedelta(hours=HORIZON)).strftime("%Y-%m-%dT%H:%MZ"),
            "forecast_cfs": round(float(res["hybrid"])), "lo_cfs": round(float(res["hybrid_lo"])),
            "hi_cfs": round(float(res["hybrid_hi"])), "persistence_cfs": round(float(res["persist"])),
            "actual_cfs": None}


def update_log(log_path: Path, new: dict | None, recent: pl.DataFrame) -> pl.DataFrame:
    """Append today's forecast (once per issue time) and fill in actuals that are now known."""
    if log_path.exists():
        log = pl.read_csv(log_path, schema_overrides={c: (pl.Utf8 if c.endswith("utc") else pl.Float64)
                                                      for c in LOG_COLUMNS})
    else:
        log = pl.DataFrame(schema={c: (pl.Utf8 if c.endswith("utc") else pl.Float64) for c in LOG_COLUMNS})
    if new and new["issued_utc"] not in set(log["issued_utc"].to_list()):
        log = pl.concat([log, pl.DataFrame([new], schema=log.schema)], how="vertical_relaxed")
    out_col = balance.col(config.OUTFLOW)
    if recent.height and out_col in recent.columns:
        last = recent.drop_nulls(out_col)["time"].max()
        obs = (recent.filter(pl.col("time") < last)          # the newest hour may still be filling up
               .drop_nulls(out_col)
               .select(pl.col("time").dt.strftime("%Y-%m-%dT%H:%MZ").alias("valid_utc"),
                       pl.col(out_col).round(0).alias("_obs")))
        log = (log.join(obs, on="valid_utc", how="left")
               .with_columns(pl.coalesce("actual_cfs", "_obs").alias("actual_cfs")).drop("_obs"))
    log = log.sort("issued_utc")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log.write_csv(log_path)
    return log


def track_record(log: pl.DataFrame) -> dict:
    done = log.filter(pl.col("actual_cfs").is_not_null())
    if done.height == 0:
        return {"n": 0}
    y, f, p = (done[c].to_numpy().astype(float) for c in ("actual_cfs", "forecast_cfs", "persistence_cfs"))
    lo, hi = done["lo_cfs"].to_numpy(), done["hi_cfs"].to_numpy()
    return {"n": done.height, "mae_cfs": float(np.mean(np.abs(f - y))), "mae_persistence_cfs": float(np.mean(np.abs(p - y))),
            "closer_share": float(np.mean(np.abs(f - y) < np.abs(p - y))),
            "in_range_share": float(np.mean((y >= lo) & (y <= hi)))}


# ---------------------------------------------------------------- status

def daily_gap(hourly: pl.DataFrame, lags: dict) -> pl.DataFrame:
    if any(balance.col(s) not in hourly.columns for s in config.SITES):   # a gauge sent nothing at all
        return pl.DataFrame(schema={"date": pl.Date, "gap_cfs": pl.Float64, "outflow_cfs": pl.Float64, "hours": pl.UInt32})
    out = pl.col(balance.col(config.OUTFLOW))
    inflow = pl.sum_horizontal([pl.col(balance.col(s)).shift(lags[s]["lag_hours"]) for s in config.INFLOWS])
    ok = pl.all_horizontal([pl.col(balance.col(s)).shift(lags[s]["lag_hours"]).is_not_null() for s in config.INFLOWS]) & out.is_not_null()
    return (hourly.with_columns((out - inflow).alias("gap"), ok.alias("ok"), out.alias("q"))
            .filter("ok").group_by(pl.col("time").dt.date().alias("date"))
            .agg(pl.col("gap").mean().alias("gap_cfs"), pl.col("q").mean().alias("outflow_cfs"), pl.len().alias("hours"))
            .filter(pl.col("hours") >= 20).sort("date"))


def status(recent_daily: pl.DataFrame, normal_daily: pl.DataFrame, days: int = 7, today: date | None = None) -> dict:
    """Is the balance closing this week? `normal_daily`: daily gaps from normal periods of the history.

    Only the last `days` calendar days count, however few of them are usable.
    """
    today = today or datetime.now(timezone.utc).date()
    # compare like with like: the range of 7-day medians in normal periods, not of single days
    weekly = normal_daily.sort("date")["gap_cfs"].rolling_median(days, min_samples=max(3, days - 2)).drop_nulls()
    ref = weekly if weekly.len() >= 30 else normal_daily["gap_cfs"]
    lo, hi = (float(ref.quantile(q)) for q in (0.05, 0.95))
    last = recent_daily.filter(pl.col("date") >= today - timedelta(days=days)).tail(days)
    base = {"normal_lo_cfs": lo, "normal_hi_cfs": hi, "days": last.height}
    if last.height < MIN_STATUS_DAYS:
        return {**base, "state": "unknown",
                "headline": "There are not enough reliable readings this week to check the gauges",
                "detail": "In winter, ice can affect the gauges. USGS marks those readings as estimated, and this check leaves them out."}
    g = float(last["gap_cfs"].median())
    pct = 100 * g / float(last["outflow_cfs"].median())
    state = "normal" if lo <= g <= hi else ("high" if g > hi else "low")
    head = {"normal": "The gap is within its usual range",
            "high": "Green Island is reading higher than usual compared with the two rivers",
            "low": "Green Island is reading lower than usual compared with the two rivers"}[state]
    detail = (f"The median gap over {last.height} days was {g:+,.0f} cfs ({pct:+.1f}%). A positive gap means Green Island "
              f"read higher than the two rivers combined. Outside the long offset, 9 weeks in 10 fall between {lo:+,.0f} and {hi:+,.0f} cfs.")
    if state == "normal":
        detail += " One week in this range does not rule out a longer problem."
    return {**base, "state": state, "gap_cfs": g, "gap_pct": pct, "headline": head, "detail": detail,
            "from": str(last["date"].min()), "to": str(last["date"].max())}


# ---------------------------------------------------------------- run

def run(run_dir: Path, cache_dir: Path, docs: Path, rain_history: pl.DataFrame | None,
        normal_daily: pl.DataFrame) -> dict:
    readings = pl.read_parquet(run_dir / "readings_flagged.parquet")
    hist = clean.to_hourly(readings.filter(pl.col("param") == config.FLOW))
    if rain_history is not None:
        hist = hist.join(rain_history, on="time", how="left")
    _, bal_summary = balance.flow_balance(hist)
    lags = bal_summary["lags"]
    history_end = hist["time"].max()

    recent = recent_hourly(cache_dir / "recent")
    if recent.height == 0:   # an outage, not a quiet river: fail, so the run is marked and tried again
        raise RuntimeError("USGS returned no recent readings for any gauge")
    try:
        rain = recent_rain()
    except Exception as exc:  # weather service down: forecast without the newest rain
        print(f"! recent rain unavailable: {exc}")
        rain = None
    if rain is not None and recent.height:
        recent = recent.join(rain, on="time", how="left")
    hourly = combine(hist, recent)
    if rain is not None and rain_history is not None:
        # fill rain for the hours between the archive's end and the recent window
        for c in [c for c in rain.columns if c.startswith("rain_")]:
            fill = dict(zip(rain["time"], rain[c]))
            hourly = hourly.with_columns(pl.struct("time", c).map_elements(
                lambda r, c=c: r[c] if r[c] is not None else fill.get(r["time"]), return_dtype=pl.Float64).alias(c))

    new = make_forecast(hourly, lags, history_end)
    log = update_log(docs / "forecast_log.csv", new, recent)
    st = status(daily_gap(recent, lags), normal_daily)
    result = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "latest": new,
              "track": track_record(log), "status": st,
              "data_through_utc": recent["time"].max().strftime("%Y-%m-%dT%H:%MZ") if recent.height else None}
    (run_dir / "live.json").write_text(json.dumps(result, indent=2, default=str))
    return result
