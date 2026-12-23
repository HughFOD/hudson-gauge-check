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
    f["C"] = f["C"] * np.where((t >= 480) & (t < 800), 1.25, 1.0)          # C reads 25% high for 320 days
    # ten ordinary reaches elsewhere, so the network-wide "normal year swing" has something to go on
    for i in range(10):
        f[f"P{i}"] = base * (0.3 + 0.05 * i) * np.exp(rng.normal(0, .05, n))
        f[f"Q{i}"] = f[f"P{i}"] * 1.04 * np.exp(rng.normal(0, .03, n))
    area = {"A": 50, "B": 40, "D": 80, "C": 95, "E": 180, "F": 190, "Z": 1000,
            **{f"P{i}": 95.0 for i in range(10)}, **{f"Q{i}": 100.0 for i in range(10)}}
    g = pl.DataFrame({"monitoring_location_id": list(area), "drainage_area": [float(v) for v in area.values()],
                      "monitoring_location_name": list(area), "lon": [float(i) for i in range(len(area))],
                      "lat": [float(i % 5) for i in range(len(area))]})
    up = {"C": ["A", "B"], "E": ["C", "A", "B", "D"], "F": ["E", "C", "A", "B", "D"], "A": [], "B": [], "D": [],
          "Z": ["A"],                                                        # Z: upstream gauge covers too little
          **{f"Q{i}": [f"P{i}"] for i in range(10)}, **{f"P{i}": [] for i in range(10)}}
    daily = pl.concat([pl.DataFrame({"monitoring_location_id": k, "date": days, "value": v, "qualifier": None},
                                    schema_overrides={"qualifier": pl.Utf8}) for k, v in f.items()])
    return g, up, daily


def test_reaches_use_immediate_upstream_gauges_only():
    g, up, _ = _network()
    rs = {r["down"]: r["up"] for r in N.reaches(g, up)}
    assert {k: v for k, v in rs.items() if not k.startswith("Q")} == {"C": ["A", "B"], "E": ["C", "D"], "F": ["E"]}


def test_planted_drift_is_found_and_attributed(tmp_path):
    g, up, daily = _network()
    res = N.run(g, up, daily, n_boot=100)
    keys = {f["key"]: f for f in res["flagged"]}
    assert "C<A+B" in keys and "F<E" not in keys
    c = keys["C<A+B"]
    assert 18 < c["step_pct"] < 28
    # C's other reach moves with the step; A and B have no other reach, so nobody is named outright
    assert c["attribution"]["support"]["C"] == 1.0 and c["attribution"]["culprit"] is None
    assert abs((date.fromisoformat(c["start"]) - date(2022, 1, 1)).days - 480) < 45
    if "E<C+D" in keys:
        assert keys["E<C+D"]["step_pct"] < 0 and keys["E<C+D"]["attribution"]["support"]["C"] == 1.0
    N.plot_map(g, res, tmp_path / "m.png")
    assert (tmp_path / "m.png").exists()
