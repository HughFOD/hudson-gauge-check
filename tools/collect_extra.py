"""Download the extra data the attribution and live features need (development helper).

- Neighbouring USGS gauges, used to work out which of the three gauges drifted:
    Hudson River at Stillwater (01331095), upstream of the Waterford gauge
    Hoosic River near Eagle Bridge (01334500), joins the Hudson between the two
    Mohawk River at Vischer Ferry Dam (01356190), upstream of the Cohoes gauge
- The last 30 days of flow at the three main gauges, up to now.
- Recent and forecast rainfall from the Open-Meteo forecast API.
"""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hudson import config, fetch  # noqa: E402

# candidates; the ones with no flow data are simply skipped
NEIGHBOURS = {"fort_edward": "USGS-01327750", "stillwater": "USGS-01331095", "batten_kill": "USGS-01329490",
              "hoosic": "USGS-01334500", "schenectady": "USGS-01354500", "vischer_ferry": "USGS-01356190",
              "rotterdam": "USGS-01354330", "kinderhook": "USGS-01361000"}
out = Path("data/extra")
out.mkdir(parents=True, exist_ok=True)
today = date.today()

# every gauge with a discharge time series near the confluence
try:
    from dataretrieval import waterdata
    meta, _ = waterdata.get_time_series_metadata(bbox=[-74.4, 42.6, -73.3, 43.5], parameter_code="00060")
    cols = [c for c in ("monitoring_location_id", "monitoring_location_name", "computation_period_identifier",
                        "begin", "end", "last_modified") if c in meta.columns]
    meta[cols].to_csv(out / "discharge_series_nearby.csv", index=False)
    print(meta[cols].to_string()[:6000])
except Exception as e:
    print("! metadata", type(e).__name__, e)

for name, sid in NEIGHBOURS.items():
    try:
        df = fetch.fetch_one(sid, "00060", date(2022, 1, 1), today, Path("data/raw"))
        print(name, sid, None if df is None else df.height)
    except Exception as e:
        print("!", name, e)

for name, s in config.SITES.items():
    try:
        df = fetch.fetch_one(s["id"], "00060", today - timedelta(days=30), today + timedelta(days=1), out / "recent")
        print("recent", name, None if df is None else df.height)
    except Exception as e:
        print("! recent", name, e)

rain = {}
for basin, pts in config.RAIN_POINTS.items():
    for lat, lon in pts:
        r = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": lat, "longitude": lon, "hourly": "precipitation",
            "past_days": 30, "forecast_days": 2, "timezone": "UTC"}, timeout=60)
        rain[f"{basin}|{lat},{lon}"] = r.json().get("hourly")
(out / "rain_forecast_api.json").write_text(json.dumps(rain))
print("rain points", len(rain))
