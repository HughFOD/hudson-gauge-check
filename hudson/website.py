"""Build a static project website (docs/) from the latest analysis results.

Every number on the page is computed here from the pipeline's output files,
so re-running the analysis and then this script keeps the site truthful.
"""
from __future__ import annotations

import html
import json
import shutil
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import config

MODELS = {"persistence": "No change", "physics": "Mass balance", "ridge": "Linear (ridge)",
          "gbm": "Boosted trees", "hybrid": "Balance + trees"}
REPO_URL = "https://github.com/HughFOD/hudson-gauge-check"  # optional: paste your GitHub repo link here, e.g. "https://github.com/you/hudson-flow"


def latest_run(out: Path) -> Path:
    runs = [p for p in out.iterdir() if p.is_dir() and p.name != "demo" and (p / "flow_balance.parquet").exists()]
    if not runs:
        sys.exit("No real-data results found. Run step3_run_real_data.py first.")
    return max(runs, key=lambda p: (p / "flow_balance.parquet").stat().st_mtime)


def stats(run: Path) -> dict:
    s: dict = {"run": run.name}
    start, _, end = run.name.partition("_")
    s["start"], s["end"] = start, end

    rd = pl.read_parquet(run / "readings_flagged.parquet")
    s["readings"] = rd.height
    s["flagged"] = int(rd["bad"].sum())
    flow = rd.filter(pl.col("param") == config.FLOW)
    s["gauges"] = (flow.group_by("site").agg(
        pl.len().alias("n"), pl.col("bad").mean().alias("flagged"),
        pl.col("flag_estimated").sum().alias("estimated"), pl.col("flag_flatline").sum().alias("stuck"),
        pl.col("flag_spike").sum().alias("spikes"), pl.col("is_provisional").sum().alias("provisional"),
    ).sort("site").to_dicts())

    b = pl.read_parquet(run / "flow_balance.parquet").filter(~pl.col("incomplete"))
    out_col = f"{config.OUTFLOW}__{config.FLOW}"
    daily = (b.group_by(pl.col("time").dt.date().alias("d"))
             .agg(pl.col(out_col).mean().alias("o"), pl.col("predicted_cfs").mean().alias("p"), pl.len().alias("h"))
             .filter(pl.col("h") >= 20)
             .with_columns((100 * (pl.col("o") - pl.col("p")) / pl.col("o")).alias("m")))
    s["hourly_abs"] = float(b["residual_pct"].abs().median())
    s["median_flow"] = {site: float(b[f"{site}__{config.FLOW}"].median()) for site in config.SITES}
    s["daily_median"] = float(daily["m"].median())
    s["days"] = daily.height
    by_month = (daily.group_by(pl.col("d").dt.truncate("1mo").alias("month"))
                .agg((pl.col("o") - pl.col("p")).median().alias("gap"), pl.len().alias("n")).filter(pl.col("n") >= 10))
    s["lowest_month"] = by_month.sort("gap").row(0, named=True) if by_month.height else None
    monthly = (daily.group_by(pl.col("d").dt.month().alias("month")).agg(pl.col("m").median().alias("m"))
               .sort("month"))
    s["monthly"] = monthly.to_dicts()
    peak = monthly.sort("m", descending=True).row(0, named=True)
    s["peak_month"], s["peak_pct"] = date(2000, peak["month"], 1).strftime("%B"), peak["m"]
    low = monthly.filter(pl.col("month").is_in([12, 1, 2, 3])).get_column("m")
    s["winter_pct"] = float(low.median()) if low.len() else float("nan")

    s["forecasts"] = []
    for h in config.HORIZONS:
        p = run / f"forecasts_{h}h.parquet"
        if not p.exists():
            continue
        f = pl.read_parquet(p)
        y = f["y"].to_numpy()
        base = np.mean(np.abs(f["persistence"].to_numpy() - y))
        row = {"h": h}
        for m in MODELS:
            mae = np.mean(np.abs(f[m].to_numpy() - y))
            row[m] = {"mae": mae, "skill": 1 - mae / base}
        lo, hi = f["hybrid_lo"].to_numpy(), f["hybrid_hi"].to_numpy()
        row["coverage"] = float(np.mean((y >= lo) & (y <= hi)))
        s["forecasts"].append(row)
    inv = run / "investigation.json"
    s["inv"] = json.loads(inv.read_text()) if inv.exists() else None
    live = run / "live.json"
    s["live"] = json.loads(live.read_text()) if live.exists() else None
    if s["inv"] and s["inv"].get("changepoint"):
        c = s["inv"]["changepoint"]
        outside = daily.filter(~pl.col("d").is_between(date.fromisoformat(c["start"]), date.fromisoformat(c["end"])))
        s["gap_outside_cfs"] = float((outside["o"] - outside["p"]).median())
        s["gap_outside_pct"] = float(outside["m"].median())
    elif s["inv"] and s["inv"]["offset_periods"]:
        p = s["inv"]["offset_periods"][0]
        outside = daily.filter(~pl.col("d").is_between(date.fromisoformat(p["start"]),
                                                       date.fromisoformat(p["end"]).replace(day=28)))
        s["gap_outside_cfs"] = float((outside["o"] - outside["p"]).median())
        s["gap_outside_pct"] = float(outside["m"].median())
    return s


def pct(v, signed=False, d=1):
    t = f"{v:.{d}f}%"
    return ("+" + t) if signed and v > 0 else t




FONTS = ("https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800"
         "&family=Instrument+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap")

# Layout: a dark "river at night" hero that states the question and the answer,
# then the story told as findings, each a headline + explanation + evidence.
CSS = """
:root{--paper:#f6f8f9;--panel:#ffffff;--ink:#0e1f26;--muted:#4f646c;--line:#d5dfe2;
--river:#0f5e6e;--river2:#3a9bb0;--signal:#d99a1e;--bad:#b4462d;--good:#1f7a4d;
--hero:#0b1d24;--hero-ink:#e6f0f1;--hero-muted:#9db5ba;
--display:"Archivo",system-ui,sans-serif;--body:"Instrument Sans",system-ui,sans-serif;--mono:"JetBrains Mono",ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root{--paper:#0d1518;--panel:#132027;--ink:#e3ecee;--muted:#9ab0b6;--line:#24363d;
--river:#5fc0d3;--river2:#8ad6e4;--signal:#f0c25a;--bad:#ef8a6f;--good:#6fd39f;--hero:#071216;color-scheme:dark}}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%;scroll-behavior:smooth}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.6 var(--body)}
a{color:var(--river)}a:focus-visible,.btn:focus-visible{outline:2px solid var(--signal);outline-offset:3px}
.wrap{max-width:68rem;margin:0 auto;padding-left:max(20px,env(safe-area-inset-left));padding-right:max(20px,env(safe-area-inset-right))}
.narrow{max-width:44rem}
/* hero */
.hero{background:var(--hero);color:var(--hero-ink);position:relative;overflow:hidden}
.hero .wrap.home{display:block;padding-top:1.4rem;padding-bottom:0;font:500 .8rem/1 var(--mono);position:relative}.hero .home a{color:var(--hero-muted);text-decoration:none}.hero .home a:hover{color:var(--hero-ink);text-decoration:underline}
.hero .wrap{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);grid-template-rows:auto 1fr;gap:0 3rem;padding-top:4.5rem;padding-bottom:4.5rem}
.eyebrow{font:500 .78rem/1 var(--mono);letter-spacing:.12em;text-transform:uppercase;color:var(--signal)}
h1{font:700 clamp(1.6rem,2.9vw,2.35rem)/1.18 var(--display);font-stretch:100%;letter-spacing:-.01em;margin:.9rem 0 1.2rem;text-wrap:balance}
.hero .diagram{grid-column:2;grid-row:1/span 2;align-self:center}
.lede a,.for a{color:var(--hero-ink)}.for{max-width:36rem;margin:0 0 1.6rem;font-size:1rem}
.lede{font-size:1.2rem;line-height:1.55;color:var(--hero-ink);max-width:36rem;margin:0 0 1.6rem}
.answer{border-left:3px solid var(--signal);padding:.2rem 0 .2rem 1rem;margin:0 0 2rem;max-width:36rem}
.answer b{display:block;font:700 1.05rem var(--display);font-stretch:105%;margin-bottom:.3rem;color:#fff}
.answer span{color:var(--hero-muted);font-size:1rem}
.latest{margin:-.9rem 0 1.6rem;max-width:36rem;font-size:1rem}.latest a{color:var(--hero-ink)}
.caption{margin:.4rem auto 0;max-width:30rem;font-size:.85rem;line-height:1.45;color:var(--hero-muted)}
.btns{display:flex;flex-wrap:wrap;gap:.75rem}
.btn{display:inline-block;padding:.7rem 1.15rem;border-radius:999px;font:600 .95rem var(--body);text-decoration:none}
.btn.primary{background:var(--signal);color:#1a1405}.btn.ghost{color:var(--hero-ink);border:1px solid #3b5660}
.confluence{width:100%;height:auto;display:block}
.confluence .r{fill:none;stroke:#3a9bb0;stroke-linecap:round}
.confluence .g{fill:var(--hero);stroke:#e6f0f1;stroke-width:2.5}
.confluence .n{fill:#e6f0f1;font:600 15px var(--body)}
.confluence .q{fill:#f0c25a;font:500 13px var(--mono)}
.unit{margin:.6rem auto 0;max-width:30rem;font-size:.92rem;line-height:1.5;color:var(--hero-muted);border-top:1px solid #1f3a43;padding-top:.7rem}
.unit b{color:#f0c25a;font:600 .9rem var(--mono)}
.ticks{position:absolute;right:0;top:0;bottom:0;width:22px;border-left:1px solid #1f3a43;
background:repeating-linear-gradient(to bottom,#2c4a54 0 1px,transparent 1px 12px);opacity:.7}
/* stats strip */
.strip{background:var(--panel);border-bottom:1px solid var(--line)}
.strip .wrap{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0}
.stat{padding:1.5rem 1.25rem 1.4rem;border-right:1px solid var(--line)}.stat:last-child{border-right:0}
.stat b{display:block;font:700 clamp(1.5rem,3vw,2.1rem)/1.1 var(--display);font-stretch:108%;font-variant-numeric:tabular-nums;color:var(--river)}
.stat span{display:block;margin-top:.35rem;font-size:.9rem;color:var(--muted);line-height:1.4}
/* sections */
section{padding:4.5rem 0 1rem}
h2{font:800 clamp(1.7rem,3.4vw,2.4rem)/1.12 var(--display);font-stretch:108%;letter-spacing:-.01em;margin:0 0 1rem;text-wrap:balance}
h3{font:700 clamp(1.3rem,2.4vw,1.6rem)/1.2 var(--display);font-stretch:105%;margin:.35rem 0 .8rem;text-wrap:balance}
p{margin:0 0 1rem}.muted{color:var(--muted)}
.idea{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:2.5rem;align-items:center}
.equation{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:1.4rem 1.5rem;font:500 1rem/1.9 var(--mono)}
.equation .big{font:700 1.25rem var(--display);font-stretch:105%;color:var(--ink);display:block;margin-bottom:.4rem}
.equation em{font-style:normal;color:var(--river)}
.steps{list-style:none;padding:0;margin:1.5rem 0 0;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1rem}
.steps li{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:1rem 1.1rem}
.steps b{display:block;font:700 1rem var(--display);margin-bottom:.25rem}.steps span{font-size:.93rem;color:var(--muted)}
.finding{display:grid;grid-template-columns:minmax(0,.9fr) minmax(0,1.1fr);gap:2.5rem;padding:2.5rem 0;border-top:1px solid var(--line);align-items:start}
.finding:first-of-type{border-top:0}
.tag{font:500 .75rem/1 var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--river)}
.tag.warn{color:var(--bad)}
.evidence{min-width:0}
figure{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:.8rem}
figure img{display:block;width:100%;max-width:100%;height:auto;border-radius:6px;background:#fff}
figcaption{font-size:.85rem;color:var(--muted);margin-top:.55rem;line-height:1.45}
.tablewrap{overflow-x:auto;-webkit-overflow-scrolling:touch;background:var(--panel);border:1px solid var(--line);border-radius:12px}
table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}
th,td{padding:.6rem .8rem;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:500;font-size:.82rem}
tr:last-child td{border-bottom:0}td.best{color:var(--good);font-weight:600}td.neg{color:var(--bad)}
.callout{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--signal);border-radius:10px;padding:1rem 1.2rem;margin-top:1rem}
.learned{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem;margin-top:1.5rem}
.learned div{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:1.2rem}
.learned b{display:block;font:700 1.05rem var(--display);margin-bottom:.4rem}.learned span{color:var(--muted);font-size:.95rem}
.built{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.5rem;margin-top:1.2rem;font-size:.95rem}
.built b{font:500 .75rem var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--muted);display:block;margin-bottom:.4rem}
code{font-family:var(--mono);font-size:.88em}
/* today */
.today{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:1rem;margin-top:1.2rem}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:1.2rem 1.3rem}
.card b.big{display:block;font:700 clamp(1.7rem,3.4vw,2.3rem)/1.1 var(--display);font-stretch:108%;font-variant-numeric:tabular-nums;color:var(--river);margin:.35rem 0 .25rem}
.card p{margin:.4rem 0 0;font-size:.95rem;color:var(--muted)}
.state{display:inline-block;font:500 .75rem/1 var(--mono);letter-spacing:.1em;text-transform:uppercase;padding:.35rem .6rem;border-radius:999px;border:1px solid var(--line)}
.state.normal{color:var(--good)}.state.high,.state.low{color:var(--bad)}.state.unknown{color:var(--muted)}
footer{margin-top:4rem;padding:2rem 0 3rem;border-top:1px solid var(--line);font-size:.88rem;color:var(--muted)}
@media (max-width:600px){.tablewrap table{font-size:.82rem}.tablewrap td,.tablewrap th{padding-left:.45rem;padding-right:.45rem;white-space:normal}}
@media (max-width:860px){.hero .wrap,.idea,.finding{grid-template-columns:minmax(0,1fr)}.hero .wrap{padding-top:3rem;padding-bottom:3rem}.hero .diagram{grid-column:1;grid-row:auto;margin-bottom:2rem}
.strip .wrap{grid-template-columns:repeat(2,minmax(0,1fr))}.stat:nth-child(2){border-right:0}.stat:nth-child(-n+2){border-bottom:1px solid var(--line)}
.steps,.learned,.built,.today{grid-template-columns:minmax(0,1fr)}.ticks{display:none}section{padding-top:3rem}}
"""


MIN_SCORED = 75       # forecasts needed before the live record can say much about skill
# Says so when the forecast's time has passed, and when the page has not been rebuilt for three days.
SCRIPT = """<script>
(function(){
  var now=Date.now(), built=Date.parse("BUILT");
  document.querySelectorAll("[data-expires]").forEach(function(p){if(now>Date.parse(p.dataset.expires))p.hidden=false});
  if(now-built>3*864e5){
    document.querySelectorAll("[data-stale]").forEach(function(p){p.hidden=false});
    document.querySelectorAll("[data-latest]").forEach(function(a){a.textContent="Daily updates have paused. "+a.textContent});
  }
})();
</script>"""


def build(root: Path) -> Path:
    run = latest_run(root / "output")
    s = stats(run)
    docs = root / "docs"
    img = docs / "img"
    img.mkdir(parents=True, exist_ok=True)
    charts = {}
    for name in ("monthly_gap", "flow_balance", "storm_forecast", "skill_by_horizon", "neighbours"):
        src = run / f"{name}.png"
        if src.exists():
            shutil.copy(src, img / src.name)
            charts[name] = f"img/{src.name}"

    e = html.escape
    yrs = f"{s['start'][:4]}–{s['end'][:4]}"
    n_days = (date.fromisoformat(s["end"]) - date.fromisoformat(s["start"])).days
    n_years = {3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}.get(round(n_days / 365.25), f"{n_days / 365.25:.0f}")
    names = {"upper_hudson": "Upper Hudson", "mohawk": "Mohawk at Cohoes", "green_island": "Green Island"}
    ids = {k: v["id"].replace("USGS-", "") for k, v in config.SITES.items()}
    q = s["median_flow"]
    inv = s.get("inv")
    per = inv["offset_periods"][0] if inv and inv["offset_periods"] else None
    cp = inv.get("changepoint") if inv else None
    if cp and per:  # the fitted dates replace the month-by-month rule of thumb
        per = {**per, "start": cp["start"], "end": cp["end"], "months": round((date.fromisoformat(cp["end"]) - date.fromisoformat(cp["start"])).days / 30.44),
               "median_gap_cfs": cp["step_cfs"]}
    nb = inv.get("neighbours") if inv else None
    verdict = nb["verdict"]["site"] if nb and nb.get("verdict") else None

    def fig(key, cap):
        return (f'<figure><img src="{charts[key]}" alt="{e(cap)}" loading="lazy">'
                f'<figcaption>{e(cap)}</figcaption></figure>') if key in charts else ""

    best12 = None
    frows = ""
    for f in s["forecasts"]:
        main = {m: f[m] for m in MODELS if m != "persistence"}
        best = max(main, key=lambda m: main[m]["skill"])
        if f["h"] == 12:
            best12 = (best, main[best]["skill"])
        cells = "".join(
            f'<td class="{"best" if m == best else ("neg" if f[m]["skill"] < 0 else "")}">{f[m]["skill"]:+.0%}</td>'
            for m in MODELS if m != "persistence")
        frows += f"<tr><td>{f['h']} hours</td>{cells}<td>{f['coverage']:.0%}</td></tr>"
    fhead = "".join(f"<th>{e(MODELS[m])}</th>" for m in MODELS if m != "persistence")
    # headline: the model the site actually publishes every day (hybrid, 12 hours ahead)
    live12 = next((f for f in s["forecasts"] if f["h"] == 12), None)
    best_skill = live12["hybrid"]["skill"] if live12 and "hybrid" in live12 else \
        max((f[m]["skill"] for f in s["forecasts"] for m in MODELS if m != "persistence"), default=0)

    grows = "".join(
        f"<tr><td>{e(names.get(g['site'], g['site']))}</td><td>{g['n']:,}</td><td>{pct(100 * g['flagged'])}</td>"
        f"<td>{g['estimated']:,}</td><td>{g['stuck']:,}</td><td>{g['spikes']:,}</td></tr>"
        for g in s["gauges"])

    # --- the story -------------------------------------------------------------
    if per:
        p_start, p_end = date.fromisoformat(per["start"]), date.fromisoformat(per["end"])
        size = f"about {round(per['median_gap_cfs'], -2):,.0f} cubic feet per second (cfs)"
        who = (f" Comparisons with other gauges further upstream suggest the problem is at {names[verdict]}, but I don't know the cause." if verdict
               else " That points to a measurement problem at one gauge, but I don't know the cause.")
        usual = s.get("gap_outside_pct", s["daily_median"])
        answer = (f"Most of the time, the gauges agree. Green Island usually reads about {pct(abs(usual), d=0)} {'higher' if usual >= 0 else 'lower'} than the "
                  f"two upstream gauges combined, though single weeks vary much more. From {p_start:%B %Y} to {p_end:%B %Y}, the difference "
                  f"grew by {size}.{who}")
        stat3 = (f"{per['months']} months", "when Green Island read well above the two rivers feeding it")
    else:
        answer = (f"Green Island usually reads about {pct(abs(s['daily_median']), d=0)} "
                  f"{'higher' if s['daily_median'] >= 0 else 'lower'} than the two rivers combined, though single weeks vary much more.")
        stat3 = (pct(s["daily_median"], True), "typical daily gap between inflow and outflow")

    canal_block = ""
    if inv:
        if inv.get("canal_diff_lo") is not None:
            dcf = inv["canal_diff_cfs"]
            canal_sentence = (f"In cubic feet per second the gap is {abs(dcf):,.0f} cfs {'larger' if dcf > 0 else 'smaller'} "
                              f"with the canal open than closed (95% range {inv['canal_diff_lo']:+,.0f} to "
                              f"{inv['canal_diff_hi']:+,.0f} cfs).")
        else:
            canal_sentence = (f"In cubic feet per second the gap is about the same with the canal open "
                              f"({inv['gap_open_cfs']:,.0f}) as closed ({inv['gap_closed_cfs']:,.0f}).")
        from .investigate import CANAL_SEASONS
        in_test = [y for y in range(int(s["start"][:4]), int(s["end"][:4]) + 1) if y in CANAL_SEASONS]
        canal_yrs = f"{in_test[0]}–{in_test[-1]}" if in_test else yrs
        canal_step = f"{round(per['median_gap_cfs'], -2):,.0f}" if per else "1,000"
        canal_block = f"""
<div class="finding">
  <div><div class="tag warn">Finding 2</div><h3>The canal doesn't explain the step</h3>
  <p>The gap looks seasonal, and the Erie Canal diverts part of the Mohawk around its gauge and returns it to the
  Hudson above Green Island, so it is the obvious candidate. I tested it against the canal's real opening and
  closing dates for {canal_yrs}, leaving out the offset year.</p>
  <p>{canal_sentence} The gap moved the expected way at only {inv['events_consistent']} of {inv['events_total']}
  openings and closings. Much of the seasonal look comes from using percent, because the river is low in
  late summer. Whatever the canal adds, it is far too small to make a year-long {canal_step} cfs step.</p></div>
  <div class="evidence">{fig('monthly_gap', 'Median daily gap by month (cfs). Blue bands: canal open. Orange: months above 1,000 cfs.')}</div>
</div>"""
    def months_text(ep):
        a, b = date.fromisoformat(ep["start"]), date.fromisoformat(ep["end"])
        if a == b:
            return f"{a:%B %Y}"
        return f"{a:%B}–{b:%B %Y}" if a.year == b.year else f"{a:%B %Y}–{b:%B %Y}"

    end_day = date.fromisoformat(s["end"])
    partial = end_day.replace(day=1) if (end_day + timedelta(days=1)).month == end_day.month else None
    episodes = []
    for ep in (inv or {}).get("later_episodes", []):
        a, b, n = date.fromisoformat(ep["start"]), date.fromisoformat(ep["end"]), ep["months"]
        if partial and b == partial:          # the month still under way doesn't count yet
            if n == 1:
                continue
            b, n = (b - timedelta(days=1)).replace(day=1), n - 1
        episodes.append({"start": str(a), "end": str(b), "months": n})
    since = ""
    if episodes:
        answer += " The gap has widened again since, for shorter spells."
        texts = [months_text(ep) for ep in episodes]
        listed = texts[0] if len(texts) == 1 else ", ".join(texts[:-1]) + " and " + texts[-1]
        since = (f"<p>It has come back since, for shorter spells: {listed}, when the monthly gap was again above "
                 f"1,000 cfs. The newest months use provisional data, which USGS may still revise. The check at the "
                 f"top of the page looks at the last 7 days. Daily noise is large, so a step this size shows up over "
                 f"weeks, not days.</p>")

    step_block = ""
    if per:
        if cp:
            d = lambda k: date.fromisoformat(cp[k])  # noqa: E731
            cp_table = f"""<div class="tablewrap"><table><thead><tr><th></th><th>Best estimate</th><th>95% range</th></tr></thead><tbody>
  <tr><td>Started</td><td>{d('start'):%b %-d, %Y}</td><td>{d('start_lo'):%b %Y} – {d('start_hi'):%b %Y}</td></tr>
  <tr><td>Ended</td><td>{d('end'):%b %-d, %Y}</td><td>{d('end_lo'):%b %Y} – {d('end_hi'):%b %Y}</td></tr>
  <tr><td>Size of the step</td><td>{cp['step_cfs']:+,.0f} cfs</td><td>{cp['step_lo']:+,.0f} to {cp['step_hi']:+,.0f} cfs</td></tr>
  <tr><td>Fitted level the rest of the time (mean)</td><td>{cp['baseline_cfs']:+,.0f} cfs</td><td>{cp['baseline_lo']:+,.0f} to {cp['baseline_hi']:+,.0f} cfs</td></tr>
  </tbody></table></div>
  <p class="muted" style="font-size:.85rem;margin-top:.5rem">Fitted as a step that switches on and then off, choosing the two dates
  that explain the daily gap best. Ranges from refitting {cp['n_boot']:,} times on the data reshuffled in
  {cp['block_days']}-day blocks, so stormy and dry spells stay together. Simulations of data like this suggest these
  "95%" ranges catch the true value closer to 90% of the time, so read them as a little narrow. The end is less certain because Green Island
  published mostly estimated values in 2024.</p>"""
            method = ""
        else:
            cp_table, method = "", ""
        step_block = f"""
<div class="finding">
  <div><div class="tag">Finding 3</div><h3>The real pattern is a year-long step</h3>
  <p>From {p_start:%B %Y} to {p_end:%B %Y} the gap rises by about {round(per['median_gap_cfs'], -2):,.0f} cfs, then falls
  back. The exact end date is uncertain, because Green Island has few usable readings in 2024. Outside that period the median daily gap is {s.get('gap_outside_cfs', 0):,.0f} cfs
  ({pct(s.get('gap_outside_pct', 0), True)}).</p>
  <p>The cause is not known. A gap that lasts about a year looks more like a measurement problem than the weather. A change
  in how the dams or locks were run has not been ruled out. The gap also tends to be larger in autumn, which this
  project does not explain. USGS has since approved the record for that year, so the offset is still in the official data.</p>
  {method}</div>
  <div class="evidence">{cp_table}</div>
</div>"""

    which_block = ""
    if per and (nb or (inv and inv["calibration"])):
        trows = "".join(
            f"<tr><td>{e(names[t['site']])}</td>"
            f"<td class=\"{'neg' if t['clear'] else ''}\">{t['change_pct']:+.1f}%</td>"
            f"<td>{t['change_lo_pct']:+.1f}% to {t['change_hi_pct']:+.1f}%</td></tr>"
            for t in (nb["tests"] if nb else []))
        ntable = ("<div class=\"tablewrap\" style=\"margin-top:1rem\"><table><thead><tr><th>Gauge vs. upstream gauges</th>"
                  "<th>During the offset</th><th>95% range</th></tr></thead>"
                  f"<tbody>{trows}</tbody></table></div>") if trows else ""
        cal = {(r["site"], r["in_offset_period"]): r for r in inv["calibration"]}
        cell = lambda r: f"{r['median_error_pct']:+.0f}% <span class=\"muted\">({r['measurements']})</span>" if r else "–"  # noqa: E731
        crows = "".join(f"<tr><td>{e(names[k])}</td><td>{cell(cal.get((k, True)))}</td><td>{cell(cal.get((k, False)))}</td></tr>"
                        for k in names if (k, True) in cal or (k, False) in cal)
        ctable = ("<div class=\"tablewrap\" style=\"margin-top:1rem\"><table><thead><tr><th>Gauge vs. hand measurements</th>"
                  f"<th>During the offset</th><th>Other times</th></tr></thead><tbody>{crows}</tbody></table></div>"
                  "<p class=\"muted\" style=\"font-size:.85rem;margin-top:.5rem\">Median difference between the gauge's average "
                  "for the day and the USGS crew's measurement that day; number of visits in brackets.</p>") if crows else ""
        cal = {(r["site"], r["in_offset_period"]): r for r in inv["calibration"]}
        gi_in, gi_out = cal.get(("green_island", True)), cal.get(("green_island", False))
        hand = (f"<p>The USGS crews' hand measurements lean the same way but are too noisy to settle it. During the "
                f"offset, Green Island's daily average ran a median {gi_in['median_error_pct']:+.0f}% above the crews' "
                f"measurements ({gi_in['measurements']} visits), against {gi_out['median_error_pct']:+.0f}% at other times, "
                f"and single visits range widely. Green Island sits by the Troy dam, where flow swings within a day, and "
                f"the data gives only the date of each visit, so each is compared with the day's average.</p>") if (verdict == "green_island" and gi_in and gi_out) else ""
        g = {t["site"]: t for t in nb["tests"]} if nb else {}
        if verdict and verdict in g:
            others = [t for k, t in g.items() if k != verdict]
            lead = (f"<p>Compared with independent USGS gauges further upstream, {names[verdict]} read "
                    f"{g[verdict]['change_pct']:+.0f}% more than usual during the offset (95% range "
                    f"{g[verdict]['change_lo_pct']:+.0f}% to {g[verdict]['change_hi_pct']:+.0f}%). "
                    + " ".join(f"{names[t['site']]} moved {t['change_pct']:+.0f}%, within its normal wobble."
                               for t in others)
                    + " On its own that ratio shift accounts for roughly half of the step, so it points to Green Island "
                      "without explaining the whole gap.</p>")
            head = f"The evidence points to {names[verdict]}"
        else:
            lead, head = "<p>Neither test singles out one gauge clearly yet.</p>", "Which gauge moved?"
        which_block = f"""
<div class="finding">
  <div><div class="tag">Finding 4</div><h3>{e(head)}</h3>
  <p>The balance only shows that the three gauges disagree. To find which one is off, I checked each against gauges
  that are not part of the balance: the Hudson at Fort Edward, the Batten Kill and the Hoosic River above Waterford,
  and the Mohawk at Schenectady above Cohoes. A gauge that reads correctly keeps a steady ratio to its neighbours.</p>
  {lead}{hand}{since}</div>
  <div class="evidence">{fig('neighbours', 'Each gauge against the gauges upstream of it, by month, as % above its usual ratio. Months with fewer than 15 ice-free days are left out.')}
  {ntable}{ctable}</div>
</div>"""

    network_block = ""
    nf = root / "docs" / "network.json"
    net = json.loads(nf.read_text()) if nf.exists() else None
    if net and net.get("reaches_checked"):
        def short(name):
            import re
            n = (name or "").strip()
            if n.isupper():
                n = n.title()
            n = re.sub(r"\b(Near|At|Above|Below|Bl|Nr)\b", lambda m: m.group(1).lower(), n)
            n = re.sub(r"\b(Ny|Pa|Vt|Nh|Me|Ma|Ct|Nj|Ri|De)$", lambda m: m.group(1).upper(), n)
            return re.sub(r"(?<!,) (NY|PA|VT|NH|ME|MA|CT|NJ|RI|DE)$", r", \1", n)

        events = {}
        for f in net["flagged"]:
            who = f["attribution"]["culprit"]
            k = who or f["key"]
            events.setdefault(k, []).append(f)
        rows, hudson_found = [], False
        for k, fs in sorted(events.items(), key=lambda kv: -max(abs(f["step_pct"]) for f in kv[1])):
            f = max(fs, key=lambda f: abs(f["step_pct"]))
            who = f["attribution"]["culprit"]
            if f["down"] == "USGS-01358000" or who == "USGS-01358000":
                hudson_found = True
            left = f["attribution"].get("not_ruled_out", [])
            if who:
                gname = short(net["names"].get(who))
            elif len(left) == 1:
                gname = ""   # one gauge left untested is not the same as one gauge pointed to
            else:
                gname = ""
            a, b = date.fromisoformat(f["start"]), date.fromisoformat(f["end"])
            rows.append(f"<tr><td style=\"white-space:normal\">{e(short(f['down_name']))}<br><span class=\"muted\" style=\"font-size:.8rem\">"
                        f"{a:%b %Y} – {b:%b %Y}{(' · possible: ' + e(gname)) if gname else ''}</span></td>"
                        f"<td>{f['step_pct']:+.0f}%</td></tr>")
        if (docs / "img" / "network_map.png").exists():
            charts["network_map"] = "img/network_map.png"
        named = sum(1 for k, fs in events.items() if fs[0]["attribution"]["culprit"])
        table = ("<div class=\"tablewrap\" style=\"margin-top:1rem\"><table><thead><tr><th>Reach ending at</th><th>Step</th>"
                 f"</tr></thead><tbody>{''.join(rows[:12])}</tbody></table></div>"
                 "<p class=\"muted\" style=\"font-size:.85rem;margin-top:.5rem\">Step: the downstream gauge's flow against the "
                 "upstream gauges added together, shifted by this much between the dates. \"Possible\" names the one gauge whose other reaches moved with the step. Largest first.</p>") if rows else ""
        tested = net.get("candidates_tested", net["reaches_checked"])
        expected = round(0.05 * tested)
        if len(net["flagged"]) <= expected:
            verdict_sentence = (f"On simulated copies of these reaches with weather but no gauge problem, the screen "
                                f"flags about 1 in 20, or about {expected} here, so this is no more than weather alone "
                                f"would produce: across the region the gauges mostly agree with each other.")
        else:
            verdict_sentence = (f"On simulated copies of these reaches with weather but no gauge problem, the screen "
                                f"flags about 1 in 20, or about {expected} here, so some of these are likely weather "
                                f"alone. Some could also be water management, such as a dam or intake between the "
                                f"gauges changing how it operates. These are leads to check, not verdicts.")
        named_sentence = ("In none of them can the gauges' other reaches single out one gauge yet." if named == 0 else
                          f"In {named} of them, every gauge's other reaches could be checked and only one gauge's "
                          f"moved with the step, which is what a measurement problem looks like.")
        network_block = f"""
<div class="finding">
  <div><div class="tag">Finding {{N_NET}}</div><h3>The same check on {net['reaches_checked']:,} river reaches</h3>
  <p>Nothing about the method is specific to the Hudson. I ran it on every river reach in New York, New England,
  New Jersey and Pennsylvania where USGS gauges sit at both ends and the upstream gauges drain most of the
  downstream catchment: {net['gauges_with_data']:,} gauges with daily records, linked through the USGS river network.</p>
  <p>{net.get('reaches_too_small_to_test', 0)} of the {net['reaches_checked']} reaches never shift by more than 5%.
  Of the {tested} that do, {len(net['flagged'])} show a step bigger than normal wet and dry years would make.
  {verdict_sentence}</p>
  <p class="muted" style="font-size:.85rem">Each reach is compared on ice-free days (April to November) when the river
  isn't at low flow, using the ratio of downstream flow to the upstream gauges added together. A step counts as clear
  when reshuffled copies of the same reach without a step almost never (under 1%) produce one as big. The Hudson
  reach above isn't on the list: with daily summaries and ice-free days only, its gap tends to be larger in autumn, so it
  doesn't look like a single on-off step. The screen is deliberately strict: a filter for big, clean steps, not a
  full audit.</p>
  <p class="muted" style="font-size:.85rem">Re-run every week on the newest data, {date.fromisoformat(net['period'][0]):%b %Y} to
  {date.fromisoformat(net['period'][1]):%b %Y}.</p></div>
  <div class="evidence">{fig('network_map', 'Grey: reaches checked, each line joining an upstream gauge to the downstream one. Orange: reaches with a clear step; circles mark the gauge whose other reaches moved too.')}
  {table}</div>
</div>"""

    from zoneinfo import ZoneInfo
    ny = ZoneInfo("America/New_York")
    built_utc = datetime.now(timezone.utc)
    built = built_utc.astimezone(ny)
    lv = s.get("live")
    if lv:
        st = lv.get("status") or {}
        state = st.get("state", "unknown")
        label = {"normal": "Usual range", "high": "Gap is high", "low": "Gap is low"}.get(state, "Not enough data")
        status_card = (f'<div class="card"><span class="state {e(state)}">{e(label)}</span>'
                       f'<b class="big">{st["gap_cfs"]:+,.0f} cfs</b>' if "gap_cfs" in st else
                       f'<div class="card"><span class="state {e(state)}">{e(label)}</span>')
        status_card += (f'<p><b>{e(st.get("headline", ""))}.</b> {e(st.get("detail", ""))}</p>'
                        + (f'<p>Days checked: {date.fromisoformat(st["from"]):%b %-d} to {date.fromisoformat(st["to"]):%b %-d}.</p>'
                           if st.get("from") else "") + "</div>")
        f = lv.get("latest")
        tr = lv.get("track") or {"n": 0}
        n = tr.get("n", 0)
        if n:
            inside = round(tr["in_range_share"] * n)
            track = (f"<p>Track record: {n} forecast{'s' if n > 1 else ''} checked. The average miss was {tr['mae_cfs']:,.0f} cfs, "
                     f"against {tr['mae_persistence_cfs']:,.0f} cfs for assuming no change. "
                     + ("That is too few forecasts to rule out luck. " if n < MIN_SCORED else "")
                     + f"{inside} of {n} landed inside the 90% range.</p>")
        else:
            track = "<p>Each forecast is saved before the outcome is known and checked afterwards.</p>"
        log_link = '<p><a href="forecast_log.csv">Every forecast so far (CSV)</a></p>'
        if not f:
            fc_card = ('<div class="card"><span class="state">12-hour forecast · Green Island</span>'
                       '<p><b>No forecast today.</b> At least one gauge has no reliable reading from the last few hours, '
                       f'so a forecast would not be a fair test.</p>{track}{log_link}</div>')
        else:
            t0 = datetime.strptime(f["issued_utc"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc).astimezone(ny)
            t1 = datetime.strptime(f["valid_utc"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc).astimezone(ny)
            fc_card = (f'<div class="card"><span class="state">12-hour forecast · Green Island</span>'
                       f'<b class="big">{f["forecast_cfs"]:,.0f} cfs</b>'
                       f'<p data-expires="{f["valid_utc"]}" hidden><b>This time has passed.</b> The next forecast comes with the next daily update.</p>'
                       f'<p>Forecast for {t1:%-I %p %a %b %-d} (New York time), 90% range {f["lo_cfs"]:,.0f}–{f["hi_cfs"]:,.0f} cfs. '
                       f'Made from readings up to {t0:%-I %p %a %b %-d}, when the river was at {f["persistence_cfs"]:,.0f} cfs.</p>'
                       f'{track}{log_link}</div>')
        where = {"normal": "Green Island is within its usual range", "high": "Green Island is reading higher than usual",
                 "low": "Green Island is reading lower than usual"}.get(state)
        if where and st.get("from"):
            a, b = date.fromisoformat(st["from"]), date.fromisoformat(st["to"])
            latest_line = f"Latest check, {a:%b %-d} to {b:%b %-d}: {where}."
        else:
            latest_line = f"Latest check, {built:%b %-d}: there are too few reliable readings to compare the gauges."
    else:
        latest_line = f"The check for {built:%b %-d} could not be completed."
        status_card = ('<div class="card"><span class="state unknown">Not available</span><p><b>The latest check could not be '
                       'completed.</b> The findings below are not affected.</p></div>')
        fc_card = ""
    # The notice below is shown by a short script when the page is more than three days old.
    today_block = f"""
<section id="today">
  <div class="tag">Latest check · updated daily</div>
  <h2>Are the gauges agreeing this week?</h2>
  <p class="callout" data-stale hidden><b>Last updated {built:%B %-d, %Y}.</b> Daily updates have paused, so these are not today's readings.</p>
  <p class="narrow">This check runs every day on the newest USGS readings. They are provisional, so USGS may revise them.
  When all three gauges have recent readings, the page also forecasts Green Island's flow 12 hours ahead.</p>
  <div class="today">{status_card}{fc_card}</div>
</section>"""

    repo = f'<a class="btn ghost" href="{e(REPO_URL)}">Code on GitHub</a>' if REPO_URL else ""
    best_sentence = (f"{MODELS[best12[0]]} cut 12-hour forecast error by {best12[1]:.0%}." if best12 and best12[1] > 0 else
                     "No model beat \"no change\" at 12 hours." if best12 else "")
    phys12 = live12["physics"]["skill"] if live12 else 0
    phys_sentence = ("The pure mass-balance forecast lost to \"no change\", because it cannot correct for the offset." if phys12 < 0 else "")
    n_scored = ((lv or {}).get("track") or {}).get("n", 0)
    short_record = " The record of live forecasts is still too short to confirm the back-tested skill." if lv and n_scored < MIN_SCORED else ""
    forecast_title = "Forecasting helps, modestly" if best_skill > 0 else "Forecasting does not beat \"no change\""
    live_sentence = (f"The daily forecast uses {MODELS['hybrid'].lower()}, which "
                     + (f"cut the error by {best_skill:.0%}." if best_skill > 0 else "did not beat \"no change\" at 12 hours.")) if live12 else ""
    low = s.get("lowest_month")
    winter = (f" In some winter months Green Island reads well below the two rivers instead, by {abs(low['gap']):,.0f} cfs in {low['month']:%B %Y}. "
              f"Ice at a gauge is one possible reason, but this has not been checked."
              if low and low["gap"] < -2000 and low["month"].month in (12, 1, 2, 3) else "")
    outside_sentence = (f" Outside the offset period described below, it is {pct(s['gap_outside_pct'], True)}." if "gap_outside_pct" in s else "")

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Hudson River Gauge Check | Hugh O'Donnell</title>
<meta property="og:title" content="Hudson River Gauge Check"><meta property="og:description" content="A mass-balance check of three USGS streamflow gauges on the Hudson and Mohawk rivers, {yrs}, with machine-learning flow forecasts."><meta property="og:image" content="https://hughod.com/hudson-gauge-check/og.png"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta property="og:url" content="https://hughod.com/hudson-gauge-check/"><meta property="og:type" content="website"><meta name="twitter:card" content="summary_large_image">
<meta name="description" content="A mass-balance check of three USGS streamflow gauges on the Hudson and Mohawk rivers, {yrs}, with machine-learning flow forecasts.">
<link rel="canonical" href="https://hughod.com/hudson-gauge-check/">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%230b1d24'/%3E%3Cpath d='M4 13c4-4 8 4 12 0s8 4 12 0M4 21c4-4 8 4 12 0s8 4 12 0' fill='none' stroke='%233a9bb0' stroke-width='3' stroke-linecap='round'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="{FONTS}" rel="stylesheet"><style>{CSS}</style></head><body>

<header class="hero"><div class="ticks" aria-hidden="true"></div><div class="wrap home"><a href="https://hughod.com/">Hugh O'Donnell</a></div><div class="wrap">
  <div>
    <div class="eyebrow">Data validation · Hudson River, New York</div>
    <h1>Do three Hudson River gauges agree?</h1>
    <p class="lede">This project checks whether three river gauges near Troy, New York, agree with each other. The Hudson and
    Mohawk rivers meet there, so the downstream gauge, at Green Island, should read about the same as the two upstream gauges
    added together. <a href="https://hughod.com/notes/hudson.html">What is this?</a></p>
  </div>
  <div class="diagram"><svg class="confluence" viewBox="0 0 520 312" role="img" aria-label="The upper Hudson and Mohawk rivers join and flow past the Green Island gauge">
    <path class="r" d="M70 60 C 210 60, 230 165, 330 165" stroke-width="{3 + 9 * q['upper_hudson'] / max(q.values()):.1f}"/>
    <path class="r" d="M70 270 C 210 270, 230 165, 330 165" stroke-width="{3 + 9 * q['mohawk'] / max(q.values()):.1f}"/>
    <path class="r" d="M330 165 L 440 165" stroke-width="{3 + 9 * q['green_island'] / max(q.values()):.1f}"/>
    <circle class="g" cx="70" cy="60" r="8"/><circle class="g" cx="70" cy="270" r="8"/><circle class="g" cx="450" cy="165" r="8"/>
    <text class="n" x="70" y="35" text-anchor="start">Upper Hudson</text><text class="q" x="70" y="96">{q['upper_hudson']:,.0f} cfs</text>
    <text class="n" x="70" y="305">Mohawk</text><text class="q" x="70" y="246">{q['mohawk']:,.0f} cfs</text>
    <text class="n" x="450" y="138" text-anchor="end">Green Island</text><text class="q" x="450" y="200" text-anchor="end">{q['green_island']:,.0f} cfs</text>
  </svg>
  <p class="caption">Median flow at each gauge, {yrs}. Medians do not add exactly. Line width shows flow.</p>
  <p class="unit"><b>1 cfs</b> is one cubic foot of water, about 28 litres, flowing past a gauge each second.
  Green Island's typical {q['green_island']:,.0f} cfs is roughly {round(q['green_island'] * 28.3168, -4):,.0f} litres every second.</p></div>
  <div>
    <div class="answer"><b>What I found</b><span>{e(answer)}</span></div>
    <p class="for">The U.S. Geological Survey (USGS) runs the gauges. Anyone who uses their data can see here when the readings
    may be unreliable.</p>
    <p class="latest"><a href="#today" data-latest>{e(latest_line)}</a></p>
    <div class="btns"><a class="btn primary" href="#findings">See the findings</a>{repo}</div>
  </div>
</div></header>

<div class="strip"><div class="wrap">
  <div class="stat"><b>{s['readings']:,}</b><span>sensor readings checked, every 15 minutes for {n_years} years</span></div>
  <div class="stat"><b>{pct(100 * s['flagged'] / s['readings'])}</b><span>flagged as unreliable: stuck, spiking, iced or estimated</span></div>
  <div class="stat"><b>{e(stat3[0])}</b><span>{e(stat3[1])}</span></div>
  <div class="stat"><b>{abs(best_skill):.0%}</b><span>{"less" if best_skill >= 0 else "more"} 12-hour forecast error than assuming the river stays the same, in back-testing</span></div>
</div></div>

<main class="wrap">
{today_block}
<section id="idea">
  <div class="idea">
    <div class="narrow"><div class="tag">The idea</div><h2>Three gauges, one rule</h2>
    <p>Near Troy, New York, the Mohawk River joins the Hudson. The U.S. Geological Survey measures the flow on each
    river and again just downstream at Green Island, where they have combined.</p>
    <p>So the water passing Green Island should equal what came down the two rivers an hour or two earlier. When it
    doesn't, either a gauge is wrong or water is getting in or out somewhere nobody measures. Finding out which is
    the whole project.</p></div>
    <div class="equation"><span class="big">Green Island ≈ Upper Hudson + Mohawk</span>
    measured at Green Island now<br>≈ <em>upper Hudson</em>, about 1 hour earlier<br>+ <em>Mohawk</em>, about 1 hour earlier<br>
    <span class="muted">USGS gauges {ids['upper_hudson']}, {ids['mohawk']} and {ids['green_island']}</span></div>
  </div>
  <ol class="steps">
    <li><b>Clean</b><span>Flag stuck sensors, fake spikes, ice and estimated values in every reading.</span></li>
    <li><b>Balance</b><span>Check the water adds up between the gauges, hour by hour.</span></li>
    <li><b>Investigate</b><span>Test explanations for where it doesn't, against outside evidence.</span></li>
    <li><b>Forecast</b><span>Predict Green Island 6–24 hours ahead from upstream flows and rain.</span></li>
  </ol>
</section>

<section id="findings">
  <h2>What I found</h2>
<div class="finding">
  <div><div class="tag">Finding 1</div><h3>Most of the time, the gauges agree</h3>
  <p>Over all days, the median gap between Green Island and the two rivers is {pct(s['daily_median'], True)} of the flow.{outside_sentence}{winter}</p>
  <p>Hour to hour the gap is larger, typically {pct(s['hourly_abs'])} of the flow in either direction, because the dams and locks between the gauges
  hold water back and release it in pulses. That noise is real river behaviour, not bad data.</p></div>
  <div class="evidence">{fig('flow_balance', 'Top: Green Island against the two upstream gauges added together. Bottom: the gap, hour by hour.')}</div>
</div>
{canal_block}
{step_block}
{which_block}
{network_block.replace("{N_NET}", str(4 + bool(which_block)))}
<div class="finding">
  <div><div class="tag">Finding {4 + bool(which_block) + bool(network_block)}</div><h3>{pct(100 * s['flagged'] / s['readings'])} of readings needed a quality flag</h3>
  <p>Most flags are routine: periods USGS marks as estimated, often because of ice, plus stuck or spiking sensors. For most of 2024 Green Island
  only published estimated values every two hours, and the Mohawk gauge's water-quality sensors (conductance and temperature) were stuck or
  spiking for long stretches.</p></div>
  <div class="evidence"><div class="tablewrap"><table><thead><tr><th>Flow gauge</th><th>Readings</th><th>Flagged</th><th>Estimated</th><th>Stuck</th><th>Spikes</th></tr></thead>
  <tbody>{grows}</tbody></table></div></div>
</div>
<div class="finding">
  <div><div class="tag">Finding {5 + bool(which_block) + bool(network_block)}</div><h3>{forecast_title}</h3>
  <p>Four models predict Green Island's flow ahead of time, each compared with assuming no change. Each is trained only on the past and scored on the
  future, as it would be used. Skill is the share of error removed compared with assuming the flow stays the same.</p>
  <p>{best_sentence} {live_sentence} {phys_sentence} The 90% ranges are tuned on recent errors and hold about as well as the table shows overall, but less
  well in winter, when ice makes the river harder to predict.{short_record}</p></div>
  <div class="evidence"><div class="tablewrap"><table><thead><tr><th>Ahead</th>{fhead}<th>Inside 90% range</th></tr></thead><tbody>{frows}</tbody></table></div>
  <p class="muted" style="font-size:.85rem;margin-top:.5rem">Best model per horizon in green. Negative means worse than "no change".</p>
  {fig('storm_forecast', 'The largest storm in the test period: 12-hour-ahead forecasts against what was measured, with the 90% range.')}</div>
</div>
</section>

<section id="learned">
  <h2>What I learned</h2>
  <div class="learned">
    <div><b>Physics beats rules</b><span>A sensor drifting out of calibration still reports believable numbers. Only checking it against its neighbours exposes it.</span></div>
    <div><b>Units matter</b><span>In percent, the gap looked strongly seasonal. In cubic feet per second much of that pattern went away, which made the canal an unlikely explanation.</span></div>
    <div><b>Report what lost</b><span>In the first full run, the simple physics forecast lost to "no change". Saying so is more useful than hiding it.</span></div>
  </div>
</section>

<section id="built">
  <h2>How it's built</h2>
  <div class="built">
    <div><b>Data</b>USGS Water Data API (15-minute readings and field measurements), Open-Meteo rainfall.</div>
    <div><b>Methods</b>Python, polars, scikit-learn. Walk-forward testing (train on the past, test on what came next), leakage checks, conformal prediction intervals (ranges sized from past errors), Isolation Forest (anomaly detection).</div>
    <div><b>Checks</b>Automated tests plant known faults in simulated rivers and confirm the main checks catch them.</div>
  </div>
</section>

<footer>{'<a href="' + e(REPO_URL) + '">Code on GitHub</a> · ' if REPO_URL else ''}Data: U.S. Geological Survey; rainfall from Open-Meteo.
Results from run <code>{e(s['run'])}</code>, generated {built:%B %-d, %Y}.</footer>
</main>{SCRIPT.replace("BUILT", built_utc.strftime("%Y-%m-%dT%H:%MZ"))}</body></html>"""
    (docs / "index.html").write_text(page, encoding="utf-8")
    return docs / "index.html"


if __name__ == "__main__":
    path = build(Path.cwd())
    print(f"✅ Website built: {path}")
    print("   Preview: double-click docs/index.html in Finder.")
    print("   Publish: push to GitHub, then Settings > Pages > Branch: main, folder /docs.")
