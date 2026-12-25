"""Download what the network-wide check needs, for every stream gauge in the region.

1. Gauges: every USGS stream site in the region with a daily-mean discharge series
   that covers the study period, with its drainage area and location.
2. River network: for each gauge, the gauges upstream of it along the river
   network (USGS NLDI, upstream navigation with tributaries).
3. Daily mean discharge for all of them, by bounding-box tile and year (a few
   dozen large requests instead of one per gauge, to stay inside the API limits).

Writes data/network/. Runs on GitHub Actions; cached files are reused.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import polars as pl
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hudson import network  # noqa: E402

OUT = Path("data/network")
NLDI = "https://api.water.usgs.gov/nldi/linked-data/nwissite/{sid}/navigation/UT/nwissite"


def _retry(fn, tries=5, wait=5):
    for k in range(tries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"  retry {k + 1} after {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            time.sleep(wait * (k + 1))


def tiles(bbox, n_lon=3, n_lat=2):
    x0, y0, x1, y1 = bbox
    dx, dy = (x1 - x0) / n_lon, (y1 - y0) / n_lat
    return [[round(x0 + i * dx, 4), round(y0 + j * dy, 4), round(x0 + (i + 1) * dx, 4), round(y0 + (j + 1) * dy, 4)]
            for i in range(n_lon) for j in range(n_lat)]


def gauges(start: date, end: date) -> pl.DataFrame:
    from dataretrieval import waterdata

    path = OUT / "gauges.parquet"
    if path.exists():
        return pl.read_parquet(path)
    metas, locs = [], []
    for t in tiles(network.REGION_BBOX):
        m, _ = _retry(lambda t=t: waterdata.get_time_series_metadata(
            bbox=t, parameter_code="00060", statistic_id="00003", skip_geometry=True))
        if len(m):
            metas.append(pl.from_pandas(m[[c for c in ("monitoring_location_id", "begin", "end", "computation_period_identifier")
                                           if c in m.columns]].astype(str)))
        loc, _ = _retry(lambda t=t: waterdata.get_monitoring_locations(bbox=t, site_type_code="ST"))
        if len(loc):
            loc = loc.copy()
            loc["lon"], loc["lat"] = loc.geometry.x, loc.geometry.y
            keep = [c for c in ("monitoring_location_id", "monitoring_location_name", "state_name", "drainage_area",
                                "contributing_drainage_area", "lon", "lat") if c in loc.columns]
            locs.append(pl.from_pandas(loc[keep].astype({"drainage_area": float, "contributing_drainage_area": float},
                                                         errors="ignore")))
        print(f"tile {t}: {len(m)} daily discharge series, {len(loc)} stream sites", flush=True)
    meta = pl.concat(metas, how="diagonal_relaxed").unique("monitoring_location_id")
    meta = meta.with_columns(pl.col("begin").str.slice(0, 10).str.to_date(strict=False),
                             pl.col("end").str.slice(0, 10).str.to_date(strict=False))
    meta = meta.filter((pl.col("begin") <= start) & (pl.col("end") >= end))
    loc = pl.concat(locs, how="diagonal_relaxed").unique("monitoring_location_id")
    g = meta.select("monitoring_location_id").join(loc, on="monitoring_location_id", how="inner")
    g = g.filter(pl.col("drainage_area").cast(pl.Float64, strict=False) > 0)
    g.write_parquet(path)
    print(f"{g.height} gauges with daily discharge from {start} to {end} and a drainage area", flush=True)
    return g


def upstream(ids: list[str]) -> dict[str, list[str]]:
    path = OUT / "upstream.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    todo = [s for s in ids if s not in done]
    print(f"river network: {len(todo)} gauges to look up ({len(done)} cached)", flush=True)

    def one(sid):
        def get():
            r = requests.get(NLDI.format(sid=sid), params={"distance": network.MAX_UPSTREAM_KM}, timeout=120)
            if r.status_code == 404:
                return []
            r.raise_for_status()
            return sorted({f["properties"]["identifier"] for f in r.json().get("features", [])} - {sid})
        try:
            return sid, _retry(get, tries=5, wait=15)
        except Exception as exc:  # noqa: BLE001
            print(f"! {sid}: {type(exc).__name__}", flush=True)
            return sid, None

    with ThreadPoolExecutor(3) as pool:
        for k, (sid, ups) in enumerate(pool.map(one, todo), 1):
            if ups is not None:
                done[sid] = ups
            if k % 100 == 0:
                print(f"  {k}/{len(todo)}", flush=True)
                path.write_text(json.dumps(done))
    path.write_text(json.dumps(done))
    return done


def daily(ids: set[str], start: date, end: date) -> pl.DataFrame:
    from dataretrieval import waterdata

    parts = []
    for year in range(start.year, end.year + 1):
        path = OUT / f"daily_{year}.parquet"
        # refresh last year too: a file written in late December misses that year's last days,
        # and USGS keeps revising provisional values for months
        closed = year < date.today().year - 1
        if path.exists() and closed:
            parts.append(pl.read_parquet(path))
            continue
        a, b = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
        frames = []
        for t in tiles(network.REGION_BBOX):
            d, _ = _retry(lambda t=t: waterdata.get_daily(
                bbox=t, parameter_code="00060", statistic_id="00003", time=f"{a}/{b}", skip_geometry=True,
                properties=["monitoring_location_id", "time", "value", "approval_status", "qualifier"]))
            if len(d):
                d = d[["monitoring_location_id", "time", "value", "approval_status", "qualifier"]].copy()
                d["qualifier"] = d["qualifier"].astype(str)
                d["time"] = d["time"].astype(str).str.slice(0, 10)
                frames.append(pl.from_pandas(d))
            print(f"  daily {year} tile {t}: {len(d)} rows", flush=True)
        y = (pl.concat(frames, how="diagonal_relaxed")
             .with_columns(pl.col("time").str.to_date().alias("date"), pl.col("value").cast(pl.Float64, strict=False))
             .drop("time").unique(["monitoring_location_id", "date"]))
        y.write_parquet(path)
        parts.append(y)
    return pl.concat(parts, how="diagonal_relaxed").filter(pl.col("monitoring_location_id").is_in(list(ids)))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    start, end = network.START, network.end_date()
    g = gauges(start, end)
    ups = upstream(g["monitoring_location_id"].to_list())
    d = daily(set(g["monitoring_location_id"]), start, end)
    print(f"daily values: {d.height:,} rows for {d['monitoring_location_id'].n_unique()} gauges", flush=True)
