"""The guards around the daily update: cached copies, missing years, and what the page says when something fails."""
import datetime as dt
import sys
import types

import numpy as np
import pandas as pd
import polars as pl

import daily_update
from hudson import config, fetch
from tools import replay_status


def test_empty_reply_keeps_the_cached_year(tmp_path, monkeypatch):
    path = tmp_path / f"USGS-1_00060_{dt.date.today().year}_v2.parquet"
    pl.DataFrame({"value": [1.0, 2.0]}).write_parquet(path)
    fake = types.SimpleNamespace(get_continuous=lambda **k: (pd.DataFrame(), None))
    monkeypatch.setitem(sys.modules, "dataretrieval", types.SimpleNamespace(waterdata=fake))
    today = dt.date.today()
    assert fetch.fetch_one("USGS-1", "00060", today, today, tmp_path).height == 2


def test_missing_year_is_found_but_a_quiet_january_is_not():
    rows = [pl.DataFrame({"site": s, "param": config.FLOW,
                          "time": pl.datetime_range(dt.datetime(y, 1, 1), dt.datetime(y, 12, 31), "2h", eager=True)})
            for s in config.SITES for y in range(2022, 2027) if (s, y) != ("mohawk", 2024)]
    assert daily_update.missing_years(pl.concat(rows), dt.date(2027, 1, 5)) == ["mohawk 2024"]


def test_replay_counts_a_planted_offset():
    days = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(728)]
    gap = np.random.default_rng(0).normal(0, 500, 728)
    gap[280:560] += 5000
    d = pl.DataFrame({"date": days, "gap_cfs": gap, "outflow_cfs": [10000.0] * 728})
    r = replay_status.replay(d, days[280], days[559], [{"start": "2025-11-01", "end": "2025-11-01"}])
    assert r["offset"] == {"weeks": 40, "high": 40, "low": 0}
    assert r["later_spells"]["weeks"] in (4, 5) and r["other"]["weeks"] > 50
    assert r["other"]["high"] + r["other"]["low"] < 0.25 * r["other"]["weeks"]
