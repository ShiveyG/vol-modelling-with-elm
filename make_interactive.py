"""Interactive viewer of the results: one HTML file, every market, every model, zoomable.

    python make_interactive.py            (run from the repository folder)

Reads results/<name>_vol_index/forecasts.pkl and results/<name>_realised_vol/forecasts.pkl (whichever exist) and
data/<csv> for every market in data/indices.csv, and writes results/interactive_vol_index.html. The file has no
external dependencies (works offline, e.g. during a presentation): open it in any browser.

In the page: choose the market and the target (the vol index, or realised vol over the next 1, 5 or 21 days), tick
models on or off, drag on the chart to zoom into a period, scroll to zoom in or out, drag the grey window in the strip
below to move, double-click to reset. The table shows each model's error over the period on screen (RMSE in vol points;
for realised vol also QLIKE, the main loss of that task). The panel under the chart shows the index's daily returns (%)
over the same period, falls in red and rallies in green.

Realised vol over the next h days is plotted at the forecast date (the day the forecast is made), so it includes the
returns of the h days that follow: a crash shows up in the 21-day line up to a month before it happens."""
import json, os, pickle, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, HERE)
from pdv import data  # noqa: E402

RESULTS = os.path.join(HERE, "results")
OUT = os.path.join(RESULTS, "interactive_vol_index.html")
VOL_NAMES = {"dax": "VDAX", "sx5e": "VSTOXX", "nsei": "India VIX"}
EXCLUDE = ()                                    # models to leave out of the viewer (as in plot.py and stat_tests/common.py);
_env = os.environ.get("EXCLUDE_MODELS")         # without editing: EXCLUDE_MODELS="none", or names separated by ";"
if _env is not None:
    EXCLUDE = () if _env.strip().lower() in ("", "none") else tuple(m.strip() for m in _env.split(";") if m.strip())
MODELS = [  # key in forecasts.pkl, label, colour, dash, group, ticked at start for: "vix" (vol index), "rv" (realised vol)
    ("ELM split", "ELM split", "#c0392b", [], "This work", "vix rv"),
    ("ELM rank 1", "ELM rank 1", "#e67e22", [], "This work", ""),
    ("ELM late combination", "ELM late combination", "#8e44ad", [], "This work", ""),
    ("GL direct", "GL direct", "#1f5fa8", [6, 4], "Guyon-Lekeufack", "vix rv"),
    ("Fall only PDV-GL", "Fall only PDV-GL", "#5dade2", [2, 3], "This work", ""),
    ("GL 4-factor", "GL 4-factor", "#154360", [], "Guyon-Lekeufack", ""),
    ("GL activity only", "GL activity only", "#7fb3d5", [6, 4], "Guyon-Lekeufack", ""),
    ("ARCH(1000)", "ARCH(1000)", "#1e8449", [], "GL paper benchmarks", ""),
    ("ARCH-TSPL", "ARCH-TSPL", "#52be80", [6, 4], "GL paper benchmarks", ""),
    ("QARCH", "QARCH", "#0e6655", [2, 3], "GL paper benchmarks", ""),
    ("ZHawkes", "ZHawkes", "#45b39d", [], "GL paper benchmarks", ""),
    ("Quadratic rough Heston", "Quadratic rough Heston", "#b9770e", [], "GL paper benchmarks", ""),
    ("Threshold EWMA Heston", "Threshold EWMA Heston", "#d4ac0d", [6, 4], "GL paper benchmarks", ""),
    ("LHAR", "LHAR", "#2c3e50", [], "Other benchmarks", ""),
    ("HAR", "HAR", "#7f8c8d", [6, 4], "Other benchmarks", ""),
    ("log-HAR", "log-HAR", "#a6acaf", [2, 3], "Other benchmarks", ""),
    ("GJR-GARCH", "GJR-GARCH", "#c2185b", [], "Other benchmarks", ""),
    ("EGARCH", "EGARCH", "#880e4f", [6, 4], "Other benchmarks", ""),
    ("APARCH", "APARCH", "#f06292", [2, 3], "Other benchmarks", ""),
    ("GJR recalibrated", "GJR recalibrated", "#ad1457", [1, 3], "Other benchmarks", ""),
    ("RV -> vol index", "Realised-vol regression", "#8a8a8a", [1, 3], "Other benchmarks", ""),
]
EXTRA = ["#566573", "#a04000", "#6c3483", "#117864", "#7d6608"]           # colours for models not listed above


def r2(a):
    return [None if not np.isfinite(x) else round(float(x), 2) for x in a]


def on_axis(dates, x, t):
    """values x on the dates of this file, placed on the market's common date axis t (NaN where absent)"""
    return pd.Series(np.asarray(x, float), index=pd.DatetimeIndex(dates)).reindex(t).to_numpy()


def market(name, row):
    paths = {k: os.path.join(RESULTS, f"{name}_{k}", "forecasts.pkl") for k in ("vol_index", "realised_vol")}
    D = {k: pickle.load(open(p, "rb")) for k, p in paths.items() if os.path.exists(p)}
    if not D:
        return None
    t = pd.DatetimeIndex(sorted(set().union(*(pd.DatetimeIndex(d["dates"]) for d in D.values()))))
    px = pd.read_csv(os.path.join(HERE, "data", row["csv"]), parse_dates=["date"]).set_index("date")["price"]
    px = px[~px.index.duplicated()].dropna()
    ret = 100 * np.log(px[px > 0]).diff().reindex(t)                      # daily log return (%), from the full price series
    px = px.reindex(t)
    lab = row["label"].split(" / ")
    vol = VOL_NAMES.get(name, lab[1] if len(lab) > 1 else "vol index")
    T = {}
    if "vol_index" in D:
        d = D["vol_index"]
        T["vix"] = dict(name=f"Vol index ({vol})", label=f"{vol} (actual)", short=vol, unit=f"{vol} points",
                        actual=r2(100 * on_axis(d["dates"], d["v"], t)),
                        models={m: r2(100 * on_axis(d["dates"], f, t)) for m, f in d["F"].items() if m not in EXCLUDE})
    if "realised_vol" in D:
        d = D["realised_vol"]
        vol_of = lambda v: 100 * np.sqrt(np.maximum(on_axis(d["dates"], v, t), 0.0))
        for h in sorted(d["RV"]):
            days = f"{h} day{'s' if h > 1 else ''}"
            T[f"rv{h}"] = dict(name=f"Realised vol, next {days}", label=f"Realised vol, next {days} (actual)",
                               short=f"Realised vol ({h}d)", unit="annualised vol (%)", actual=r2(vol_of(d["RV"][h])),
                               models={m: r2(vol_of(f)) for (m, hh), f in d["F"].items() if int(hh) == int(h) and m not in EXCLUDE})
    return dict(key=name, name=lab[0], vol=vol if "vol_index" in D else "",
                t=[int(x) for x in (t.values.astype("datetime64[D]").astype(np.int64))],          # days since 1970
                index=r2(px.to_numpy(dtype=float)), ret=r2(ret.to_numpy(dtype=float)), T=T)


def main():
    reg = data.registry()
    mk = [m for m in (market(n, r) for n, r in reg.items()) if m is not None]
    if not mk:
        raise SystemExit(f"no <name>_vol_index or <name>_realised_vol results in {RESULTS}")
    spec = [dict(key=k, label=l, color=c, dash=d, group=g, on=o.split()) for k, l, c, d, g, o in MODELS if k not in EXCLUDE]
    known = {s["key"] for s in spec}
    extra = sorted({m for x in mk for tg in x["T"].values() for m in tg["models"]} - known)
    spec += [dict(key=m, label=m, color=EXTRA[i % len(EXTRA)], dash=[], group="Other benchmarks", on=[]) for i, m in enumerate(extra)]
    html = TEMPLATE.replace("__DATA__", json.dumps(mk, separators=(",", ":"))).replace("__MODELS__", json.dumps(spec))
    open(OUT, "w", encoding="utf-8").write(html)
    print(f"{len(mk)} markets ({sum('vix' in x['T'] for x in mk)} with vol-index results, "
          f"{sum(any(k.startswith('rv') for k in x['T']) for x in mk)} with realised-vol results) -> {OUT} "
          f"({os.path.getsize(OUT) / 1e6:.1f} MB)")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Volatility explorer</title>
<style>
  :root { --bg:#ffffff; --fg:#1d1d1f; --muted:#6b6b70; --grid:#ececec; --panel:#f6f6f7; --accent:#f3d9a4; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.4 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
  .wrap { max-width:1400px; margin:0 auto; padding:16px; }
  header { display:flex; flex-wrap:wrap; gap:12px 24px; align-items:center; margin-bottom:10px; }
  h1 { font-size:20px; margin:0; font-weight:600; }
  select, input[type=date], button { font:inherit; padding:5px 8px; border:1px solid #cfcfd4; border-radius:6px; background:#fff; color:var(--fg); }
  button { cursor:pointer; } button:hover { background:var(--panel); }
  .seg { display:inline-flex; border:1px solid #cfcfd4; border-radius:6px; overflow:hidden; }
  .seg button { border:0; border-radius:0; border-left:1px solid #cfcfd4; padding:5px 10px; }
  .seg button:first-child { border-left:0; }
  .seg button.on { background:#1d1d1f; color:#fff; }
  .seg button:disabled { color:#b8b8bd; cursor:not-allowed; background:#fafafa; }
  .series { margin:6px 0 10px; }
  .grp { display:flex; flex-wrap:wrap; gap:4px 16px; align-items:center; margin:3px 0; }
  .grp .gname { color:var(--muted); font-size:13px; width:210px; flex:0 0 210px; }
  .grp label { display:flex; align-items:center; gap:6px; cursor:pointer; user-select:none; }
  .grp .lnk { color:var(--muted); font-size:12px; cursor:pointer; text-decoration:underline; }
  .sw { width:22px; height:0; border-top:3px solid; display:inline-block; }
  .row { display:flex; gap:16px; align-items:flex-start; flex-wrap:wrap; }
  .chart { flex:1 1 820px; min-width:0; }
  canvas { display:block; width:100%; }
  #main { height:420px; cursor:crosshair; } #ret { height:150px; margin-top:2px; cursor:crosshair; } #over { height:70px; margin-top:6px; cursor:grab; }
  .side { flex:0 0 300px; background:var(--panel); border-radius:8px; padding:12px 14px; }
  .side h2 { font-size:14px; margin:0 0 6px; font-weight:600; }
  table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
  td, th { padding:3px 2px; } td.n, th.n { text-align:right; } th { font-weight:600; font-size:13px; color:var(--muted); text-align:left; }
  .hint { color:var(--muted); font-size:13px; margin-top:8px; }
  .tip { position:fixed; pointer-events:none; background:rgba(255,255,255,.96); border:1px solid #d5d5da; border-radius:6px;
         padding:6px 9px; font-size:13px; box-shadow:0 2px 8px rgba(0,0,0,.08); display:none; font-variant-numeric:tabular-nums; }
  .ctrl { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
</style></head>
<body><div class="wrap">
<header>
  <h1>Volatility explorer</h1>
  <div class="ctrl"><span>Market</span><select id="mkt"></select></div>
  <div class="ctrl"><span>Target</span><div class="seg" id="tgt"></div></div>
  <div class="ctrl"><span>From</span><input type="date" id="d0"><span>to</span><input type="date" id="d1">
    <button id="all">Whole period</button></div>
</header>
<div class="series" id="series"></div>
<div class="row">
  <div class="chart"><canvas id="main"></canvas><canvas id="ret"></canvas><canvas id="over"></canvas>
    <div class="hint">Drag on the chart to zoom into a period; scroll to zoom in or out; drag the window in the strip below to move it; double-click to see the whole period.
      <span id="rvnote"></span></div></div>
  <div class="side"><h2 id="errhead">Error in view</h2><table id="err"></table>
    <div class="hint" id="days"></div></div>
</div>
<div class="tip" id="tip"></div>
</div>
<script>
const MK = __DATA__;
const SPEC = __MODELS__;
const TARGETS = [["vix", "Vol index"], ["rv1", "Realised vol 1d"], ["rv5", "Realised vol 5d"], ["rv21", "Realised vol 21d"]];
const ACT = {key:"__actual", color:"#111111", dash:[]}, IDX = {key:"__index", color:"#2e8b57", dash:[]};
const ON = {vix: {__actual:true, __index:false}, rv: {__actual:true, __index:false}};   // ticks: one set for the vol index, one for realised vol
SPEC.forEach(s => { ON.vix[s.key] = s.on.includes("vix"); ON.rv[s.key] = s.on.includes("rv"); });
MK.forEach(m => Object.values(m.T).forEach(A => {                                   // first and last day with a target value
  A.i0 = A.actual.findIndex(v => v != null); let i = A.actual.length - 1; while (i > 0 && A.actual[i] == null) i--; A.i1 = i; }));
let M = MK[0], tgt = Object.keys(M.T)[0], v0 = 0, v1 = 0;                           // visible index range [v0, v1]
const $ = id => document.getElementById(id);
const fmtD = d => new Date(d * 864e5).toISOString().slice(0, 10);
const A = () => M.T[tgt], isRV = () => tgt !== "vix", on = () => ON[isRV() ? "rv" : "vix"];

const sel = $("mkt"); MK.forEach((m, i) => sel.add(new Option(m.name + (m.vol ? " / " + m.vol : ""), i)));
sel.onchange = () => { M = MK[+sel.value]; if (!M.T[tgt]) tgt = M.T.rv21 && isRV() ? "rv21" : Object.keys(M.T)[0]; buildTargets(); buildSeries(); reset(); };

function buildTargets() {
  const box = $("tgt"); box.innerHTML = "";
  TARGETS.forEach(([k, lab]) => { const b = document.createElement("button"); b.textContent = k === "vix" && M.vol ? M.vol : lab;
    b.disabled = !M.T[k]; b.title = M.T[k] ? M.T[k].name : "no results for this market"; if (k === tgt) b.className = "on";
    b.onclick = () => { if (k === tgt) return; tgt = k; buildTargets(); buildSeries(); clamp(); draw(); }; box.append(b); });
  $("rvnote").textContent = isRV() ? "Realised vol is plotted at the forecast date: the line at a date is the vol of the days that follow it." : "";
}
function buildSeries() {
  const box = $("series"); box.innerHTML = ""; const o = on();
  const chk = (row, key, label, color, dash) => {
    const l = document.createElement("label"), c = document.createElement("input");
    c.type = "checkbox"; c.checked = !!o[key]; c.dataset.key = key; c.onchange = () => { o[key] = c.checked; draw(); };
    const sw = document.createElement("span"); sw.className = "sw"; sw.style.borderTopColor = color;
    if (dash.length) sw.style.borderTopStyle = dash[0] > 3 ? "dashed" : "dotted";
    l.append(c, sw, document.createTextNode(label)); row.append(l);
  };
  const newRow = name => { const r = document.createElement("div"); r.className = "grp";
    const g = document.createElement("span"); g.className = "gname"; g.textContent = name; r.append(g); box.append(r); return r; };
  const top = newRow("Target and index");
  chk(top, "__actual", A().label, ACT.color, []);
  chk(top, "__index", M.name + " (right axis, log)", IDX.color, []);
  [...new Set(SPEC.map(s => s.group))].forEach(gname => {
    const ss = SPEC.filter(s => s.group === gname && A().models[s.key]); if (!ss.length) return;
    const r = newRow(gname); ss.forEach(s => chk(r, s.key, s.label, s.color, s.dash));
    [["all", true], ["none", false]].forEach(([t, v]) => { const a = document.createElement("span"); a.className = "lnk"; a.textContent = t;
      a.onclick = () => { ss.forEach(s => o[s.key] = v); buildSeries(); draw(); }; r.append(a); });
  });
}
function reset() { v0 = A().i0; v1 = A().i1; draw(); }
function clamp() { const a = Math.max(v0, A().i0), b = Math.min(v1, A().i1); if (b - a < 10) reset(); else { v0 = a; v1 = b; } }
$("all").onclick = reset;
$("d0").onchange = $("d1").onchange = () => {
  const a = Date.parse($("d0").value) / 864e5, b = Date.parse($("d1").value) / 864e5;
  if (isFinite(a) && isFinite(b) && b > a) { v0 = Math.max(0, lo(a)); v1 = Math.min(M.t.length - 1, lo(b)); fix(); draw(); }
};
function lo(day) { let a = 0, b = M.t.length - 1; while (a < b) { const m = (a + b) >> 1; if (M.t[m] < day) a = m + 1; else b = m; } return a; }
function fix() { if (v1 - v0 < 10) { const c = (v0 + v1) >> 1; v0 = Math.max(0, c - 5); v1 = Math.min(M.t.length - 1, c + 5); } }

function series() {
  const s = [], o = on();
  if (o.__actual) s.push({...ACT, label: A().short, y: A().actual});
  SPEC.forEach(p => { if (o[p.key] && A().models[p.key]) s.push({...p, y: A().models[p.key]}); });
  return s;
}
function setup(cv) {
  const r = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * r; cv.height = h * r; const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return [g, w, h];
}
const PAD = {l: 56, r: 64, t: 10, b: 28};
function niceTicks(a, b, n) {
  const step0 = (b - a) / n, p = Math.pow(10, Math.floor(Math.log10(step0))), e = step0 / p;
  const step = (e < 1.5 ? 1 : e < 3.5 ? 2 : e < 7.5 ? 5 : 10) * p, out = [];
  for (let x = Math.ceil(a / step) * step; x <= b + 1e-9; x += step) out.push(+x.toFixed(10)); return out;
}
function dateTicks(d0, d1, w) {
  const yrs = (d1 - d0) / 365.25, out = [];
  if (yrs > 3) { const st = yrs > 20 ? 5 : yrs > 8 ? 2 : 1, y0 = new Date(d0 * 864e5).getUTCFullYear();
    for (let y = Math.ceil(y0 / st) * st; ; y += st) { const d = Date.UTC(y, 0, 1) / 864e5; if (d > d1) break; if (d >= d0) out.push([d, "" + y]); } }
  else if (d1 - d0 < 120) { const st = d1 - d0 > 60 ? 14 : 7;                  // short windows: weekly ticks (Mondays)
    for (let d = Math.ceil(d0); d <= d1; d++) { const dt = new Date(d * 864e5); if (dt.getUTCDay() !== 1) continue;
      if (out.length && d - out[out.length - 1][0] < st) continue;
      out.push([d, dt.getUTCDate() + " " + dt.toLocaleString("en", {month: "short", timeZone: "UTC"})]); } }
  else { const mo = yrs > 1.5 ? 3 : yrs > 0.6 ? 2 : 1, s = new Date(d0 * 864e5);
    for (let y = s.getUTCFullYear(), m = s.getUTCMonth(); ; m++) { if (m > 11) { m = 0; y++; } const d = Date.UTC(y, m, 1) / 864e5;
      if (d > d1) break; if (d >= d0 && m % mo === 0) out.push([d, new Date(d * 864e5).toLocaleString("en", {month: "short", timeZone: "UTC"}) + (m === 0 || out.length === 0 ? " " + y : "")]); } }
  return out;
}
let geo = null;
function draw() {
  const [g, W, H] = setup($("main")); g.clearRect(0, 0, W, H);
  const d0 = M.t[v0], d1 = M.t[v1], X = d => PAD.l + (d - d0) / (d1 - d0 || 1) * (W - PAD.l - PAD.r);
  const S = series(), o = on(); let ymax = 0;
  S.forEach(s => { for (let i = v0; i <= v1; i++) if (s.y[i] != null && s.y[i] > ymax) ymax = s.y[i]; });
  ymax = ymax ? ymax * 1.06 : 1; const Y = y => H - PAD.b - y / ymax * (H - PAD.t - PAD.b);
  g.font = "12px -apple-system, Segoe UI, Roboto, Arial, sans-serif"; g.textBaseline = "middle";
  g.strokeStyle = "#ececec"; g.fillStyle = "#6b6b70"; g.lineWidth = 1;
  niceTicks(0, ymax, 6).forEach(v => { const y = Y(v); g.beginPath(); g.moveTo(PAD.l, y); g.lineTo(W - PAD.r, y); g.stroke(); g.textAlign = "right"; g.fillText(v, PAD.l - 6, y); });
  g.textAlign = "center"; g.textBaseline = "top";
  dateTicks(d0, d1, W).forEach(([d, l]) => { const x = X(d); g.beginPath(); g.moveTo(x, PAD.t); g.lineTo(x, H - PAD.b); g.stroke(); g.fillText(l, x, H - PAD.b + 6); });
  g.save(); g.translate(14, (H - PAD.b + PAD.t) / 2); g.rotate(-Math.PI / 2); g.textAlign = "center"; g.fillText(A().unit, 0, 0); g.restore();
  const step = Math.max(1, Math.floor((v1 - v0) / (W * 2)));
  let lmin = Infinity, lmax = -Infinity;
  if (o.__index) for (let i = v0; i <= v1; i++) { const p = M.index[i]; if (p) { lmin = Math.min(lmin, p); lmax = Math.max(lmax, p); } }
  const LY = p => H - PAD.b - (Math.log(p) - Math.log(lmin)) / ((Math.log(lmax) - Math.log(lmin)) || 1) * (H - PAD.t - PAD.b) * 0.94;
  if (o.__index && isFinite(lmin)) {
    g.textAlign = "left"; g.textBaseline = "middle"; g.fillStyle = IDX.color;
    niceTicks(lmin, lmax, 4).forEach(v => { if (v > 0) g.fillText(v.toLocaleString("en"), W - PAD.r + 6, LY(v)); });
    line(g, M.index, X, LY, IDX.color, [], 1.4, step);
  }
  S.forEach(s => line(g, s.y, X, Y, s.color, s.dash, s.key === "__actual" ? 1.6 : 1.4, step));
  g.strokeStyle = "#bdbdc2"; g.beginPath(); g.moveTo(PAD.l, PAD.t); g.lineTo(PAD.l, H - PAD.b); g.lineTo(W - PAD.r, H - PAD.b); g.stroke();
  geo = {X, Y, LY, W, H, d0, d1, ymax, lmin, lmax};
  if (sel_ && sel_.a != null) { g.fillStyle = "rgba(31,95,168,.12)"; const a = Math.min(sel_.a, sel_.b), b = Math.max(sel_.a, sel_.b); g.fillRect(a, PAD.t, b - a, H - PAD.t - PAD.b); }
  drawRet(); drawOver(); table(); $("d0").value = fmtD(d0); $("d1").value = fmtD(d1);
}
function line(g, y, X, Y, color, dash, lw, step) {
  g.strokeStyle = color; g.lineWidth = lw; g.setLineDash(dash); g.beginPath(); let pen = false;
  for (let i = v0; i <= v1; i += step) { const v = y[i]; if (v == null) { pen = false; continue; }
    const px = X(M.t[i]), py = Y(v); if (pen) g.lineTo(px, py); else { g.moveTo(px, py); pen = true; } }
  g.stroke(); g.setLineDash([]);
}
const UP = "#3a8a55", DN = "#c0504d";
function drawRet() {
  const [g, W, H] = setup($("ret")); g.clearRect(0, 0, W, H);
  const d0 = M.t[v0], d1 = M.t[v1], X = d => PAD.l + (d - d0) / (d1 - d0 || 1) * (W - PAD.l - PAD.r);
  let m = 0; for (let i = v0; i <= v1; i++) { const r = M.ret[i]; if (r != null && Math.abs(r) > m) m = Math.abs(r); }
  m = m ? m * 1.08 : 1; const T = 8, B = 8, Y = r => T + (m - r) / (2 * m) * (H - T - B);
  g.font = "12px -apple-system, Segoe UI, Roboto, Arial, sans-serif"; g.lineWidth = 1;
  g.strokeStyle = "#ececec"; g.fillStyle = "#6b6b70"; g.textBaseline = "middle"; g.textAlign = "right";
  niceTicks(-m, m, 4).forEach(v => { const y = Y(v); g.beginPath(); g.moveTo(PAD.l, y); g.lineTo(W - PAD.r, y); g.stroke(); g.fillText(v + "%", PAD.l - 6, y); });
  dateTicks(d0, d1, W).forEach(([d]) => { const x = X(d); g.beginPath(); g.moveTo(x, T); g.lineTo(x, H - B); g.stroke(); });
  g.save(); g.translate(14, H / 2); g.rotate(-Math.PI / 2); g.textAlign = "center"; g.fillText("daily return", 0, 0); g.restore();
  const n = v1 - v0 + 1, bw = Math.max(1, Math.min(8, (W - PAD.l - PAD.r) / n * 0.7)), hi = {}, lo_ = {};
  for (let i = v0; i <= v1; i++) { const r = M.ret[i]; if (r == null) continue; const x = Math.round(X(M.t[i]));
    if (r >= 0) hi[x] = Math.max(hi[x] || 0, r); else lo_[x] = Math.min(lo_[x] || 0, r); }   // one bar per pixel: keeps extremes
  const y0 = Y(0);
  g.fillStyle = UP; for (const x in hi) g.fillRect(+x - bw / 2, Y(hi[x]), bw, Math.max(1, y0 - Y(hi[x])));
  g.fillStyle = DN; for (const x in lo_) g.fillRect(+x - bw / 2, y0, bw, Math.max(1, Y(lo_[x]) - y0));
  g.strokeStyle = "#9a9aa0"; g.beginPath(); g.moveTo(PAD.l, y0); g.lineTo(W - PAD.r, y0); g.stroke();
  g.strokeStyle = "#bdbdc2"; g.beginPath(); g.moveTo(PAD.l, T); g.lineTo(PAD.l, H - B); g.stroke();
}
function drawOver() {
  const [g, W, H] = setup($("over")); g.clearRect(0, 0, W, H);
  const n = M.t.length, X = i => PAD.l + i / (n - 1) * (W - PAD.l - PAD.r), y_ = A().actual; let mx = 0;
  y_.forEach(v => { if (v > mx) mx = v; });
  g.fillStyle = "#f6f6f7"; g.fillRect(PAD.l, 0, W - PAD.l - PAD.r, H);
  g.strokeStyle = "#8a8a8a"; g.lineWidth = 1; g.beginPath(); let pen = false;
  for (let i = 0; i < n; i += Math.max(1, Math.floor(n / W))) { const v = y_[i]; if (v == null) { pen = false; continue; }
    const x = X(i), y = H - 4 - v / mx * (H - 8); if (pen) g.lineTo(x, y); else { g.moveTo(x, y); pen = true; } }
  g.stroke();
  g.fillStyle = "rgba(243,217,164,.55)"; g.strokeStyle = "#c9a24f"; g.fillRect(X(v0), 0, X(v1) - X(v0), H); g.strokeRect(X(v0), 0.5, X(v1) - X(v0), H - 1);
  overX = X;
}
function table() {
  const rows = [], y = A().actual, rv = isRV(), o = on(); let n = 0;
  SPEC.forEach(s => { const f = A().models[s.key]; if (!f || !o[s.key]) return; let se = 0, ql = 0, k = 0, kq = 0;
    for (let i = v0; i <= v1; i++) if (f[i] != null && y[i] != null) { se += (f[i] - y[i]) ** 2; k++;
      if (rv && f[i] > 0 && y[i] > 0) { const q = (y[i] / f[i]) ** 2; ql += q - Math.log(q) - 1; kq++; } }
    n = Math.max(n, k); if (k) rows.push([s, Math.sqrt(se / k), kq ? ql / kq : NaN]); });
  rows.sort((a, b) => rv ? a[2] - b[2] : a[1] - b[1]);
  const head = rv ? `<tr><th>model</th><th class="n">QLIKE</th><th class="n">RMSE</th></tr>` : `<tr><th>model</th><th class="n">RMSE</th></tr>`;
  $("errhead").textContent = rv ? "Error in view (sorted by QLIKE)" : "RMSE in view";
  $("err").innerHTML = rows.length ? head + rows.map(([s, r, q]) => `<tr><td><span class="sw" style="border-top-color:${s.color};vertical-align:middle"></span> ${s.label}</td>` +
      (rv ? `<td class="n">${isFinite(q) ? q.toFixed(3) : "-"}</td>` : "") + `<td class="n">${r.toFixed(2)}</td></tr>`).join("")
    : "<tr><td>Tick a model to see its error.</td></tr>";
  $("days").textContent = `${n} trading days on screen, ${fmtD(M.t[v0])} to ${fmtD(M.t[v1])}. Lower is better; RMSE in ${rv ? "vol points" : A().unit}.`;
}
// ---------- interaction
let sel_ = null, overX = null, dragOver = null;
const main = $("main"), over = $("over"), tip = $("tip"), retc = $("ret");
const idxAt = x => { const d = geo.d0 + (x - PAD.l) / (geo.W - PAD.l - PAD.r) * (geo.d1 - geo.d0); return Math.min(M.t.length - 1, Math.max(0, lo(d))); };
main.onmousedown = e => { sel_ = {a: e.offsetX, b: e.offsetX}; };
main.onmousemove = e => {
  if (sel_) { sel_.b = e.offsetX; draw(); tip.style.display = "none"; return; }
  if (!geo || e.offsetX < PAD.l || e.offsetX > geo.W - PAD.r) { tip.style.display = "none"; return; }
  const i = idxAt(e.offsetX), S = series(); let h = `<b>${fmtD(M.t[i])}</b>`;
  S.forEach(s => { const v = s.y[i]; if (v != null) h += `<br><span style="color:${s.color}">&#9632;</span> ${s.label}: ${v.toFixed(2)}`; });
  if (M.ret[i] != null) h += `<br><span style="color:${M.ret[i] < 0 ? DN : UP}">&#9632;</span> ${M.name} return: ${M.ret[i] > 0 ? "+" : ""}${M.ret[i].toFixed(2)}%`;
  if (on().__index && M.index[i]) h += `<br><span style="color:${IDX.color}">&#9632;</span> ${M.name}: ${M.index[i].toLocaleString("en")}`;
  tip.innerHTML = h; tip.style.display = "block";
  tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = (e.clientY + 14) + "px";
};
main.onmouseleave = () => { tip.style.display = "none"; };
addEventListener("mouseup", e => {
  if (sel_) { const a = Math.min(sel_.a, sel_.b), b = Math.max(sel_.a, sel_.b);
    if (b - a > 6) { const i0 = idxAt(a), i1 = idxAt(b); v0 = i0; v1 = i1; fix(); } sel_ = null; draw(); }
  dragOver = null; over.style.cursor = "grab";
});
main.ondblclick = reset;
retc.onmousedown = e => main.onmousedown(e); retc.onmousemove = e => main.onmousemove(e);
retc.onmouseleave = main.onmouseleave; retc.ondblclick = reset; retc.onwheel = e => main.onwheel(e);
main.onwheel = e => { e.preventDefault(); const c = idxAt(e.offsetX), f = e.deltaY > 0 ? 1.25 : 0.8, n = M.t.length;
  v0 = Math.max(0, Math.round(c - (c - v0) * f)); v1 = Math.min(n - 1, Math.round(c + (v1 - c) * f)); fix(); draw(); };
over.onmousedown = e => { const n = M.t.length, i = Math.round((e.offsetX - PAD.l) / (over.clientWidth - PAD.l - PAD.r) * (n - 1));
  if (i < v0 || i > v1) { const w = v1 - v0; v0 = Math.max(0, Math.min(n - 1 - w, i - (w >> 1))); v1 = v0 + w; draw(); }
  dragOver = {x: e.offsetX, a: v0, b: v1}; over.style.cursor = "grabbing"; };
over.onmousemove = e => { if (!dragOver) return; const n = M.t.length, w = dragOver.b - dragOver.a;
  const di = Math.round((e.offsetX - dragOver.x) / (over.clientWidth - PAD.l - PAD.r) * (n - 1));
  v0 = Math.max(0, Math.min(n - 1 - w, dragOver.a + di)); v1 = v0 + w; draw(); };
addEventListener("resize", draw);
buildTargets(); buildSeries(); reset();
</script></body></html>
"""

if __name__ == "__main__":
    main()
