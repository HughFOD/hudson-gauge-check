"""The network-wide check finds a planted drift and names the right gauge."""
from datetime import date, timedelta

import numpy as np
import polars as pl

from hudson import network as N


def _network():
    rng = np.random.default_rng(0)
    n = 1200
    days = [date(2022, 1, 1) + timedelta(days=i) for i in range(n)]
    base = np.exp(np.cumsum(rng.normal(0, 0.1, n)) * 0.3) * 1000
    f = {"A": base * 0.5 * np.exp(rng.normal(0, .05, n)), "B": base * 0.4 * np.exp(rng.normal(0, .05, n)),
         "D": base * 0.8 * np.exp(rng.normal(0, .05, n))}
    f["C"] = (f["A"] + f["B"]) * 1.05 * np.exp(rng.normal(0, .03, n))
    f["E"] = (f["C"] + f["D"]) * 1.04 * np.exp(rng.normal(0, .03, n))
    f["F"] = f["E"] * 1.05 * np.exp(rng.normal(0, .03, n))
    t = np.arange(n)
    f["C"] = f["C"] * np.where((t >= 400) & (t < 700), 1.15, 1.0)          # C reads 15% high for 300 days
    area = {"A": 50, "B": 40, "D": 80, "C": 95, "E": 180, "F": 190, "Z": 1000}
    g = pl.DataFrame({"monitoring_location_id": list(area), "drainage_area": [float(v) for v in area.values()],
                      "monitoring_location_name": list(area), "lon": [0., 1, 2, 1, 1.5, 1.5, 3], "lat": [1., 1, 0, .5, 0, -.5, 3]})
    up = {"C": ["A", "B"], "E": ["C", "A", "B", "D"], "F": ["E", "C", "A", "B", "D"], "A": [], "B": [], "D": [],
          "Z": ["A"]}                                                        # Z: upstream gauge covers too little
    daily = pl.concat([pl.DataFrame({"monitoring_location_id": k, "date": days, "value": v, "qualifier": None},
                                    schema_overrides={"qualifier": pl.Utf8}) for k, v in f.items()])
    return g, up, daily


def test_reaches_use_immediate_upstream_gauges_only():
    g, up, _ = _network()
    rs = {r["down"]: r["up"] for r in N.reaches(g, up)}
    assert rs == {"C": ["A", "B"], "E": ["C", "D"], "F": ["E"]}


def test_planted_drift_is_found_and_attributed(tmp_path):
    g, up, daily = _network()
    res = N.run(g, up, daily, n_boot=100)
    keys = {f["key"]: f for f in res["flagged"]}
    assert "C<A+B" in keys and "F<E" not in keys
    c = keys["C<A+B"]
    assert 10 < c["step_pct"] < 20 and c["attribution"]["culprit"] == "C"
    assert abs((date.fromisoformat(c["start"]) - date(2022, 1, 1)).days - 400) < 45
    if "E<C+D" in keys:
        assert keys["E<C+D"]["step_pct"] < 0 and keys["E<C+D"]["attribution"]["culprit"] == "C"
    N.plot_map(g, res, tmp_path / "m.png")
    assert (tmp_path / "m.png").exists()
