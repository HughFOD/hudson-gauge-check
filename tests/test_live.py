"""Change points, the neighbour-gauge test and the live forecast log."""
import datetime as dt

import numpy as np
import polars as pl

from hudson import attribution, changepoint, config, live


def test_changepoint_recovers_planted_step():
    d = changepoint.synthetic()
    r = changepoint.fit(d, n_boot=200)
    start, end = dt.date(2022, 1, 1) + dt.timedelta(days=330), dt.date(2022, 1, 1) + dt.timedelta(days=664)
    assert abs((r["start"] - start).days) <= 30 and abs((r["end"] - end).days) <= 45
    assert r["step_lo"] < 2500 < r["step_hi"]
    assert r["start_lo"] <= r["start"] <= r["start_hi"] and r["end_lo"] <= r["end"] <= r["end_hi"]


def _raw(site_id, values, start=dt.datetime(2022, 1, 1, tzinfo=dt.timezone.utc)):
    times = [start + dt.timedelta(minutes=15 * i) for i in range(len(values))]
    return pl.DataFrame({"monitoring_location_id": site_id, "time": times, "value": values, "qualifier": None},
                        schema_overrides={"qualifier": pl.Utf8})


def test_neighbour_test_names_the_drifting_gauge(tmp_path):
    rng = np.random.default_rng(0)
    days = 900
    n = days * 96
    t = np.arange(n) / 96
    base = 5000 + 3000 * np.sin(2 * np.pi * t / 365) + np.repeat(rng.normal(0, 800, days), 96)
    fe, bk, ho, sc = base * 0.6, base * 0.1, base * 0.2, base * 0.9
    uh = (fe + bk + ho) * 1.1 * np.repeat(rng.normal(1, 0.03, days), 96)
    mo = sc * 1.02 * np.repeat(rng.normal(1, 0.03, days), 96)
    drift = np.where((t >= 300) & (t < 600), 1.2, 1.0)                 # Green Island reads 20% high
    gi = (uh + mo) * 1.03 * drift * np.repeat(rng.normal(1, 0.03, days), 96)
    ids = {k: v["id"] for k, v in config.SITES.items()}
    nids = {k: v["id"] for k, v in attribution.NEIGHBOURS.items()}
    main = pl.concat([_raw(ids["upper_hudson"], uh), _raw(ids["mohawk"], mo), _raw(ids["green_island"], gi)])
    nb = pl.concat([_raw(nids["fort_edward"], fe), _raw(nids["batten_kill"], bk),
                    _raw(nids["hoosic"], ho), _raw(nids["schenectady"], sc)])
    start = dt.date(2022, 1, 1) + dt.timedelta(days=300)
    res = attribution.run(main, nb, start, start + dt.timedelta(days=299), tmp_path)
    assert res["verdict"]["site"] == "green_island"
    g = {r["site"]: r for r in res["tests"]}
    assert 15 < g["green_island"]["change_pct"] < 25 and not g["upper_hudson"]["clear"]
    assert (tmp_path / "neighbours.png").exists()


def test_forecast_log_fills_actuals_and_scores(tmp_path):
    path = tmp_path / "forecast_log.csv"
    out = f"{config.OUTFLOW}__{config.FLOW}"
    t0 = dt.datetime(2026, 11, 1, 12, tzinfo=dt.timezone.utc)
    new = {"issued_utc": "2026-11-01T12:00Z", "valid_utc": "2026-11-02T00:00Z", "forecast_cfs": 1000.0,
           "lo_cfs": 800.0, "hi_cfs": 1200.0, "persistence_cfs": 1300.0, "actual_cfs": None}
    empty = pl.DataFrame({"time": [t0], out: [1300.0]})
    log = live.update_log(path, new, empty)
    assert log.height == 1 and log["actual_cfs"][0] is None
    log = live.update_log(path, new, empty)                     # same issue time: not duplicated
    assert log.height == 1
    times = [t0 + dt.timedelta(hours=h) for h in range(20)]
    recent = pl.DataFrame({"time": times, out: [1100.0] * 20})
    log = live.update_log(path, None, recent)
    assert log["actual_cfs"][0] == 1100
    tr = live.track_record(log)
    assert tr["n"] == 1 and tr["mae_cfs"] == 100 and tr["closer_share"] == 1 and tr["in_range_share"] == 1


def test_status_flags_a_high_week():
    days = [dt.date(2026, 1, 1) + dt.timedelta(days=i) for i in range(200)]
    normal = pl.DataFrame({"date": days, "gap_cfs": np.random.default_rng(0).normal(0, 500, 200)})
    week = pl.DataFrame({"date": days[:7], "gap_cfs": [2500.0] * 7, "outflow_cfs": [10000.0] * 7})
    assert live.status(week, normal)["state"] == "high"
    assert live.status(week.with_columns(pl.lit(0.0).alias("gap_cfs")), normal)["state"] == "normal"
    assert live.status(week.head(2), normal)["state"] == "unknown"


def test_recent_rain_drops_forecast_hours():
    now = dt.datetime(2026, 11, 1, 2, tzinfo=dt.timezone.utc)
    hours = ["2026-11-01T00:00", "2026-11-01T01:00", "2026-11-01T02:00", "2026-11-01T03:00"]
    resp = {f"{b}|{lat},{lon}": {"time": hours, "precipitation": [1.0, 2.0, 3.0, 9.0]}
            for b, pts in config.RAIN_POINTS.items() for lat, lon in pts}
    r = live.recent_rain(now=now, responses=resp)
    assert r.height == 3 and r["rain_upper_hudson"].to_list() == [1.0, 2.0, 3.0]
