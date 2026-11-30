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

NEIGHBOURS = {"stillwater": "USGS-01331095", "hoosic": "USGS-01334500", "vischer_ferry": "USGS-01356190"}
out = Path("data/extra")
out.mkdir(parents=True, exist_ok=True)
today = date.today()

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
