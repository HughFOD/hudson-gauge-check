"""Run the network-wide check on the data from network_collect.py and write the results for the website.

Writes docs/network.json and docs/img/network_map.png.
"""
import json
import sys
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hudson import network  # noqa: E402

D = Path("data/network")
if __name__ == "__main__":
    t = time.time()
    gauges = pl.read_parquet(D / "gauges.parquet")
    upstream = json.loads((D / "upstream.json").read_text())
    daily = pl.concat([pl.read_parquet(p) for p in sorted(D.glob("daily_*.parquet"))], how="diagonal_relaxed")
    res = network.run(gauges, upstream, daily)
    res["generated"] = time.strftime("%Y-%m-%d")
    res["period"] = [str(network.START), str(daily["date"].max())]
    Path("docs/img").mkdir(parents=True, exist_ok=True)
    network.plot_map(gauges, res, Path("docs/img/network_map.png"), highlight="USGS-01358000")
    Path("docs/network.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"{res['gauges_with_data']} gauges, {res['reaches_found']} reaches, {res['reaches_checked']} checked, "
          f"{res['reaches_flagged']} flagged ({time.time() - t:.0f} s)")
    for f in res["flagged"]:
        print(f"  {f['step_pct']:+6.1f}% {f['start']}..{f['end']}  {f['down_name']}  <  {f['up_names']}"
              f"  -> {f['attribution']['culprit']}")
