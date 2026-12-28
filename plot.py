"""Every plot of the project, for one market at a time.

    python plot.py sp500                 all plots for the S&P 500 (vol index and realised vol, whichever results exist)
    python plot.py sp500 dax nky         several markets one after the other

Run from the repository folder. Market names are those in data/indices.csv. Reads RESULTS/<name>_vol_index/forecasts.pkl
and RESULTS/<name>_realised_vol/forecasts.pkl (RESULTS below) and writes every figure into the plots/ folder next to
each (PNG; PDF too for the figures meant for LaTeX). At the end it rebuilds RESULTS/interactive_vol_index.html with
make_interactive.py. A figure that cannot be made (e.g. a model missing from an old run) is skipped with a message; the
others are still made.

The same figures are made for both experiments. Vol index: one of each (<tag> = nothing, PDV = ELM split). Realised vol:
one per horizon h in RV_PLOT_H (<tag> = _h<h>, PDV = the first of RV_MAIN in the run and not in EXCLUDE); the
target is the realised vol of the next h days, plotted at the forecast date.

  1_index_and_vol            the index and its vol index (realised vol folder: its past-21-day realised vol), crises shaded
  2_gl_kernels<tag>          GL direct's two memory kernels (GL refitted on all days before GL_FIT_END)
  3_f_and_g<tag>             learned memory f and response g: rank-1 model (top), split model (bottom)
  4_vs_models<tag>_<year>    the target against PDV and GL direct: whole test period and one zoom per ZOOMS
  gl_vs_pdv<tag>             PDV against GL direct in the same two pictures: how much a return counts, how long
  impulse_gl_vs_pdv<tag>     what one 3 sd / 6 sd fall or rally does to the forecast: PDV, GL direct, Fall only PDV-GL
  shapes_<name>_<vix|h<h>>   f and g of every refit year (+ shapes_<name>_summary.txt)
  impulse_<name>_<vix|h<h>>  PDV impulse responses f(l) g(z);  response_<name>_<vix|h<h>>: the same against z, by lag
  vix_predictions_<name> / rv_predictions_<name>_h<h>    the target against every model in the run
  yearly_rmse (vol index) / yearly_qlike (realised vol)  loss per test year: ELM split, GL direct, Fall only PDV-GL

Realised vol: GL and PDV are fitted to sqrt(RV) and their forecasts are then rescaled in level to the variance (see
_rv_task in pdv/backtest.py); the f, g, kernel and impulse figures show the fitted models before that rescaling.

The GL refits behind gl_vs_pdv and impulse_gl_vs_pdv (one per refit year from FIRST_YEAR, and per horizon for realised
vol) are shared between the two; with 2_gl_kernels they take a few minutes per market and experiment."""
import os, pickle, sys, time, traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, HERE)
from pdv import data, gl  # noqa: E402
from pdv.metrics import qlike  # noqa: E402

# =============================== SETTINGS ===============================
RESULTS = os.path.join(HERE, "results")     # folder with <name>_vol_index/ and <name>_realised_vol/ results
FIRST_YEAR = 2009                               # shape / impulse figures average the refit years from here on (from 2009
LAST_YEAR = 2026                                # every training window contains 2008); all years if none qualify
ZOOMS = [("2020-01-01", "2020-12-31"), ("2024-01-01", "2024-12-31")]   # zoom windows of 4_vs_models<tag>_<year>
GL_FIT_END = "2026-01-01"                       # 2_gl_kernels: GL fitted on all days before this date (= the last refit)
RV_PLOT_H = (1, 5, 21)                          # realised vol: horizons that get the per-horizon figures (fewer = faster)
L = 1000                                        # memory window, as in the backtest
EXCLUDE = ()                                    # models to leave out of every figure (as in stat_tests/common.py); the
                                                # environment variable EXCLUDE_MODELS ("a;b", or "none") overrides it
# ========================================================================
if os.environ.get("EXCLUDE_MODELS") is not None:
    _e = os.environ["EXCLUDE_MODELS"].strip()
    EXCLUDE = () if _e.lower() in ("", "none") else tuple(m.strip() for m in _e.split(";") if m.strip())
RV_MAIN = ("ELM split",)                        # realised vol: the ELM model the figures show (first one in the run)

VOL_NAMES = {"dax": "VDAX", "sx5e": "VSTOXX", "nsei": "India VIX"}
C_ACT, C_PDV, C_PDV2, C_GL, C_GL2, C_IDX = "#111111", "#c0392b", "#e08e7f", "#1f5fa8", "#6c8ebf", "#2e8b57"
CRISES = [("2000-03-24", "2002-10-09", "Dot-com\nbust"), ("2007-10-09", "2009-03-09", "Financial\ncrisis"),
          ("2020-02-19", "2020-04-30", "COVID")]
LAG_TICKS, LAG_LABELS = [0, 5, 21, 63, 252, 999], ["same\nday", "1 week", "1 month", "3 months", "1 year", "4 years"]
PDV_ALL = ("ELM rank 1", "ELM split", "ELM late combination")
STYLE_PRES = {"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "legend.fontsize": 12,
              "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5",
              "grid.linewidth": 0.7, "axes.axisbelow": True, "savefig.dpi": 200, "pdf.fonttype": 42}
STYLE_BIG = dict(STYLE_PRES, **{"font.size": 16, "axes.titlesize": 17, "axes.labelsize": 16, "legend.fontsize": 15,
                                "xtick.labelsize": 15, "ytick.labelsize": 15})
STYLE_PAPER = {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
               "font.family": "serif"}


# =====================================================================================================================
# the market and its files
# =====================================================================================================================
class Market:
    """one market: labels, price data, result files, plot folders and the cached GL refits"""

    def __init__(self, key):
        reg = data.registry()
        if key not in reg:
            raise SystemExit(f"{key} is not in data/indices.csv (known: {', '.join(reg)})")
        row = reg[key]
        lab = row["label"].split(" / ")
        self.key, self.name = key, lab[0]
        self.vol = VOL_NAMES.get(key, lab[1] if len(lab) > 1 else "vol index")
        self.csv = os.path.join(HERE, "data", row["csv"])
        self.pk = {t: os.path.join(RESULTS, f"{key}_{t}", "forecasts.pkl") for t in ("vol_index", "realised_vol")}
        self._gl, self._data = {}, None

    def has(self, task):
        return os.path.exists(self.pk[task])

    def load(self, task):
        return pickle.load(open(self.pk[task], "rb"))

    def out(self, task):
        d = os.path.join(os.path.dirname(self.pk[task]), "plots")
        os.makedirs(d, exist_ok=True)
        return d

    def series(self):
        """(dates, daily log returns, vol index) of the csv, as the backtest reads it (loaded once)"""
        if self._data is None:
            self._data = data.load(self.csv)
        return self._data

    def gl_fit(self, V, cut, falls_only):
        """GL fitted to V's target on V's training days before the date `cut` (= the backtest's refit for that year);
        cached, so the figures share the fits. Returns kernel parameters, coefficients b, median of R2 on those days."""
        k = (V.key, str(cut), falls_only)
        if k not in self._gl:
            _, r, _ = self.series()
            idx = V.train_idx(cut)
            print(f"  {self.name}: {'Fall only PDV-GL' if falls_only else 'GL direct'} for {V.what}, trained before {cut:%Y-%m-%d} "
                  f"({len(idx)} days)", flush=True)
            _, kp, b = gl.fit_gl(r, V.fit_y, idx, falls_only, L)
            K2 = gl.kernel(L, kp[2], kp[3])
            R2b = float(np.median(gl.causal_conv(r[: idx.max() + 1] ** 2, K2)[idx]))
            self._gl[k] = (kp, b, R2b)
        return self._gl[k]


class View:
    """one target of one experiment: the vol index, or the realised vol of the next h days.
      key, task, h, tag (file suffix), what (for titles), short (legend label of the target), unit (y axis);
      dates, y (target, vol points), F {model: forecast, vol points}, S (PDV shapes of this target), Z, s_r;
      pdv / pdv_label (the PDV model the figures show), split (its shapes have f- and f+);
      fit_y (target on every day, as GL is fitted to it) and train_idx(cut) (GL's training days before `cut`)."""

    def __init__(self, mk, task, h=0):
        D = mk.load(task)
        dates, r, vix = mk.series()
        self.task, self.h, self.Z, self.s_r = task, h, np.asarray(D["ZP"]), float(D["s_r"])
        self.dates = pd.DatetimeIndex(D["dates"])
        S = pd.DataFrame(D.get("shapes", []))
        if not S.empty and "h" not in S:
            S["h"] = 0
        self.S = S[S["h"] == h] if not S.empty else S
        self.all_dates = pd.DatetimeIndex(dates)
        if task == "vol_index":
            self.key, self.tag, self.what, self.short, self.unit = "vix", "", f"the {mk.vol}", mk.vol, f"{mk.vol} points"
            self.y = 100 * np.asarray(D["v"], float)
            self.F = {m: 100 * np.asarray(f, float) for m, f in D["F"].items() if m not in EXCLUDE}
            self.fit_y = vix / 100
            self.pdv = "ELM split"
        else:
            days = f"{h} day{'s' if h > 1 else ''}"
            self.key, self.tag, self.what, self.short = f"rv{h}", f"_h{h}", f"next-{h}-day realised vol", f"realised vol, next {days}"
            self.unit = "annualised vol (%)"
            self.y = 100 * np.sqrt(np.maximum(np.asarray(D["RV"][h], float), 0))
            self.F = {m: 100 * np.sqrt(np.maximum(np.asarray(f, float), 0)) for (m, hh), f in D["F"].items()
                      if int(hh) == int(h) and m not in EXCLUDE}
            self.fit_y = np.sqrt(data.realised_variance(r, h))
            self.pdv = next((m for m in RV_MAIN if m in self.F), "ELM split")
        self.pdv_label = self.pdv
        self.split = True
        self.qlike = task != "vol_index"

    def train_idx(self, cut):
        """training days of a fit made before the date `cut`, as in pdv/backtest.py (_vix_task / _rv_task)"""
        R0 = int(np.searchsorted(self.all_dates.values, np.datetime64(pd.Timestamp(cut))))
        if self.task == "vol_index":
            idx = np.arange(L - 1, R0)
            return idx[np.isfinite(self.fit_y[idx])]
        idx = np.arange(L - 1, R0 - self.h)                                  # targets fully observed before the refit day
        return idx[np.isfinite(self.fit_y[idx]) & (self.fit_y[idx] > 0)]

    def shapes_of(self, model):
        if self.S.empty:
            return self.S
        return self.S[self.S["model"] == model]


def views(mk, task):
    if task == "vol_index":
        return [View(mk, task)]
    D = mk.load(task)
    hs = [h for h in sorted(D["RV"]) if h in RV_PLOT_H]
    return [View(mk, task, h) for h in hs]


def save(fig, folder, name, pdf=True, dpi=None, **kw):
    for ext in (("png", "pdf") if pdf else ("png",)):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), bbox_inches="tight", **({"dpi": dpi} if dpi else {}), **kw)
    plt.close(fig)
    print("  saved", os.path.join(folder, name + ".png"), flush=True)


def shape_years(S):
    ys = sorted(int(y) for y in S["year"].unique())
    return [y for y in ys if FIRST_YEAR <= y <= LAST_YEAR] or ys


def half_lag(w):
    """lag within which half of the memory's total weight lies; None when positive and negative weights largely cancel"""
    w = np.asarray(w, float)
    if abs(w.sum()) < 0.5 * np.abs(w).sum():
        return None
    return int(np.argmax(np.cumsum(w) / np.sum(w) >= 0.5))


def med_lag(vals):
    ok = [v for v in vals if v is not None]
    return f"{int(np.median(ok)) + 1} days" if len(ok) > len(vals) / 2 else "no single time scale"


def lag_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks([t + 1 for t in LAG_TICKS])
    ax.set_xticklabels(LAG_LABELS)
    ax.minorticks_off()
    ax.set_xlim(1, L)


def band(ax, x, curves, col, label, ls="-", lw=2.4):
    C = np.array(curves)
    ax.fill_between(x, np.percentile(C, 10, 0), np.percentile(C, 90, 0), color=col, alpha=0.15, lw=0)
    ax.plot(x, C.mean(0), color=col, lw=lw, ls=ls, label=label)


# =====================================================================================================================
# presentation figures (both experiments)
# =====================================================================================================================
def index_and_vol(mk, task):
    """1_index_and_vol: index (left axis, log scale) and its volatility (right axis), crises shaded. Vol index folder: the
    vol index; realised vol folder: the realised vol of the past 21 days (annualised), from the index itself"""
    def log_ticks(ax, lo, hi):
        t = [m * 10 ** k for k in range(-1, 7) for m in (1, 2, 3, 5) if lo <= m * 10 ** k <= hi]
        ax.set_yticks(t)
        ax.set_yticklabels([f"{x:,.0f}" if x >= 1 else f"{x:g}" for x in t])
        ax.minorticks_off()

    df = pd.read_csv(mk.csv, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df[np.isfinite(df["price"]) & (df["price"] > 0)].reset_index(drop=True)
    if task == "vol_index":
        df["v"] = pd.to_numeric(df["vol"], errors="coerce")
        vlab, title = f"{mk.vol} (right axis)", "When the market falls, volatility jumps"
    else:
        r = np.concatenate([[0.0], np.diff(np.log(df["price"].to_numpy(float)))])
        df["v"] = 100 * data.trailing_vol(r, 21)
        vlab, title = "realised vol, past 21 days (right axis)", "When the market falls, realised volatility jumps"
    df = df[df["date"] >= df.loc[df["v"].notna(), "date"].iloc[0]]
    with plt.rc_context(STYLE_PRES):
        fig, a1 = plt.subplots(figsize=(12, 5.5))
        a2 = a1.twinx()
        for s, e, lab in CRISES:
            if pd.Timestamp(e) < df["date"].iloc[0]:
                continue
            a2.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="#e3e3e3", lw=0, zorder=0)
            a1.text(pd.Timestamp(s) + (pd.Timestamp(e) - pd.Timestamp(s)) / 2, 1.01, lab, transform=a1.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=11, color="#444444")
        l1, = a1.plot(df["date"], df["price"], color=C_IDX, lw=1.6, label=f"{mk.name} (left axis, log scale)")
        l2, = a2.plot(df["date"], df["v"], color=C_ACT, lw=0.8, label=vlab)
        a1.set_yscale("log")
        log_ticks(a1, df["price"].min(), df["price"].max())
        a1.set_ylabel(mk.name, color=C_IDX)
        a1.tick_params(axis="y", colors=C_IDX)
        a2.set_ylabel(mk.vol if task == "vol_index" else "realised vol (%, annualised)", color=C_ACT)
        a2.set_ylim(0, None)
        a2.grid(False)
        a2.spines["right"].set_visible(True)
        a1.set_zorder(a2.get_zorder() + 1)
        a1.patch.set_visible(False)
        a1.legend(handles=[l1, l2], loc="upper left", frameon=False)
        a1.set_title(title, loc="left", pad=32)
        a1.xaxis.set_major_locator(mdates.YearLocator(5))
        a1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        fig.tight_layout()
        save(fig, mk.out(task), "1_index_and_vol")


def gl_kernels(mk, V):
    """2_gl_kernels<tag>: GL direct's two kernels as cumulative weight, GL fitted on all training days before GL_FIT_END"""
    kp, _, _ = mk.gl_fit(V, pd.Timestamp(GL_FIT_END), False)
    lag = np.arange(L)
    K1, K2 = gl.kernel(L, kp[0], kp[1]), gl.kernel(L, kp[2], kp[3])
    w1, w2 = K1 / K1.sum(), K2 / K2.sum()
    with plt.rc_context(STYLE_PRES):
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for w, col, ls, lab, off in ((w1, C_GL, "-", "trend kernel $K_1$: weights past returns", (-130, 40)),
                                     (w2, C_GL2, "--", "activity kernel $K_2$: weights past squared returns", (16, -34))):
            ax.plot(lag + 1, 100 * np.cumsum(w), color=col, lw=2.6, ls=ls, label=lab)
            h = half_lag(w)
            if h is not None:
                ax.plot([h + 1], [50], "o", color=col, ms=8)
                ax.annotate(f"half the weight\nwithin {h + 1} days", (h + 1, 50), textcoords="offset points", xytext=off,
                            fontsize=12, color=col, arrowprops=dict(arrowstyle="-", color=col, lw=0.8, shrinkA=2, shrinkB=5))
        ax.axhline(50, color="#999999", lw=0.8, ls=":")
        ax.set_ylim(0, 100)
        ax.set_ylabel("share of the total weight\ngiven to returns up to this lag (%)")
        lag_axis(ax)
        ax.set_xlabel("how long ago the return happened")
        ax.legend(loc="upper left", frameon=False)
        ax.set_title(f"GL model for {V.what} on {mk.name}: how far back it looks (power-law memory, shape fixed in advance)",
                     loc="left")
        fig.tight_layout()
        save(fig, mk.out(V.task), f"2_gl_kernels{V.tag}")


def _year_curves(S, Z, model):
    """per refit year (mean over neuron sets): g scaled so that g(-3) = 1, f scaled by the same factor, then f divided
    by its same-day value (split: both memories divided by the falls' same-day value)"""
    out = []
    S = S[S["model"] == model]
    if S.empty:
        return out
    S = S[S["year"].isin(shape_years(S))]
    for _, rows in S.groupby("year"):
        gs, fs, fms, fps = [], [], [], []
        for _, q in rows.iterrows():
            g = np.asarray(q["g"], float)
            c = np.interp(-3, Z, g)
            gs.append(g / c)
            if isinstance(q.get("fm"), np.ndarray):
                fms.append(np.asarray(q["fm"], float) * c)
                fps.append(np.asarray(q["fp"], float) * c)
            else:
                fs.append(np.asarray(q["f"], float) * c)
        g = np.mean(gs, 0)
        if fms:
            fm, fp = np.mean(fms, 0), np.mean(fps, 0)
            out.append(dict(g=g, fm=fm / fm[0], fp=fp / fm[0], hm=half_lag(fm), hp=half_lag(fp)))
        else:
            f = np.mean(fs, 0)
            out.append(dict(g=g, f=f / f[0], h=half_lag(f)))
    return out


def f_and_g(mk, V):
    """3_f_and_g<tag>: memory f and response g of the rank-1 model (top, when in the run) and the split model (bottom)"""
    if V.S.empty:
        raise RuntimeError("no shapes stored (SHAPES = True in the run)")
    R1, SP = _year_curves(V.S, V.Z, "ELM rank 1"), _year_curves(V.S, V.Z, V.pdv)
    if not SP:
        raise RuntimeError(f"needs the shapes of {V.pdv} (SHAPES = True in the run)")
    _, r, _ = mk.series()
    rare = 100 * np.mean(np.abs(r / V.s_r) > 3)
    Z = V.Z
    zs = (Z >= -5) & (Z <= 5)
    lag = np.arange(L) + 1
    rows = ([("rank-1", R1)] if R1 else []) + [("split", SP)]
    with plt.rc_context(STYLE_PRES):
        fig, ax = plt.subplots(len(rows), 2, figsize=(13, 4.25 * len(rows)), squeeze=False)
        for i, (kind, C) in enumerate(rows):
            a, b_ = ax[i, 0], ax[i, 1]
            band(a, Z[zs], [c["g"][zs] for c in C], C_PDV, "g(z)")
            name = "ELM rank 1" if kind == "rank-1" else "ELM split"
            if kind == "rank-1":
                band(b_, lag, [c["f"] for c in C], C_PDV, "f (one memory for all returns)")
                hs = [c["h"] for c in C if c["h"] is not None]
                if len(hs) > len(C) / 2:
                    h = int(np.median(hs))
                    b_.annotate(f"half the weight within {h + 1} days", (h + 1, np.mean([c["f"][h] for c in C])),
                                textcoords="offset points", xytext=(30, 30), fontsize=12, color=C_PDV,
                                arrowprops=dict(arrowstyle="-", color=C_PDV, lw=0.8))
            else:
                band(b_, lag, [c["fm"] for c in C], C_PDV, "$f_-$: memory of falls")
                band(b_, lag, [c["fp"] for c in C], C_PDV2, "$f_+$: memory of rallies", ls="--")
                b_.text(0.97, 0.62, f"half the weight within\nfalls: {med_lag([c['hm'] for c in C])}\n"
                                    f"rallies: {med_lag([c['hp'] for c in C])}",
                        transform=b_.transAxes, ha="right", va="top", fontsize=11)
                a.text(0.25, 0.9, "falls\n(use $f_-$)", transform=a.transAxes, ha="center", va="top", fontsize=11)
                a.text(0.75, 0.9, "rallies\n(use $f_+$)", transform=a.transAxes, ha="center", va="top", fontsize=11)
                b_.legend(loc="upper right", frameon=False)
            a.axhline(0, color="#999999", lw=0.8)
            a.axvline(0, color="#999999", lw=0.8)
            for s in (-1, 1):
                a.axvspan(3 * s, 5 * s, color="#eeeeee", lw=0, zorder=0)
            a.plot([-3], [1], "o", color=C_PDV, ms=6)
            a.set_xlim(-5, 5)
            a.set_xlabel("today's return z (in standard deviations)")
            a.set_ylabel("response g(z)\n(fall of 3 sd = 1)")
            lag_axis(b_)
            b_.set_xlabel("how long ago the return happened")
            b_.axhline(0, color="#999999", lw=0.8)
            b_.set_ylabel("memory weight\n(same-day weight of a fall = 1)")
            a.set_title(f"{name}: how much one return counts", loc="left")
            b_.set_title(f"{name}: how long it is remembered", loc="left")
            if i == 0:
                a.text(4, a.get_ylim()[1] * 0.92, f"rare: |z| > 3\n({rare:.1f}% of days)", ha="center", va="top",
                       fontsize=10, color="#666666")
        yrs = shape_years(V.shapes_of(V.pdv))
        fig.suptitle(f"What the ELM models learn from {mk.name} returns for {V.what} (mean over refits {yrs[0]}-{yrs[-1]}; "
                     "band = 10-90% range across years)", x=0.01, ha="left", fontsize=14)
        fig.tight_layout()
        save(fig, mk.out(V.task), f"3_f_and_g{V.tag}")


def vs_models(mk, V):
    """4_vs_models<tag>_<year>: the target against PDV and GL direct; whole test period and one zoom per ZOOMS"""
    missing = [m for m in (V.pdv, "GL direct") if m not in V.F]
    if missing:
        raise RuntimeError(f"needs {', '.join(missing)} in the run")
    t, v, p, g = V.dates, V.y, V.F[V.pdv], V.F["GL direct"]
    for zs, ze in ZOOMS:
        z0, z1 = pd.Timestamp(zs), pd.Timestamp(ze)
        w = (t >= z0) & (t <= z1) & np.isfinite(v)
        if w.sum() < 5:
            print(f"  zoom {zs} - {ze} is outside the test period: skipped")
            continue
        rm = lambda f: np.sqrt(np.nanmean((f[w] - v[w]) ** 2))
        ql = lambda f: np.nanmean(qlike((v[w] / 100) ** 2, (f[w] / 100) ** 2))
        err = (f"RMSE  {V.pdv_label} {rm(p):.2f},  GL direct {rm(g):.2f} ({V.unit})" +
               (f";  QLIKE {ql(p):.3f} / {ql(g):.3f}" if V.qlike else ""))
        with plt.rc_context(STYLE_PRES):
            fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7.5), gridspec_kw={"height_ratios": [1, 1.15]})
            for ax, sel, lw in ((a1, slice(None), 0.8), (a2, w, 1.8)):
                ax.plot(t[sel], v[sel], color=C_ACT, lw=lw + 0.3, label=f"{V.short} (actual)")
                ax.plot(t[sel], p[sel], color=C_PDV, lw=lw, label=V.pdv_label)
                ax.plot(t[sel], g[sel], color=C_GL, lw=lw, ls="--", label="GL direct")
                ax.set_ylabel(V.unit)
                ax.set_ylim(0, None)
            a1.axvspan(z0, z1, color="#f3d9a4", alpha=0.7, lw=0)
            a1.text(z0 + (z1 - z0) / 2, 0.02, "zoom", transform=a1.get_xaxis_transform(), ha="center", va="bottom", fontsize=11)
            a1.set_title(f"{mk.name}: both models forecast {V.what} from past returns alone ({t[0].year}-{t[-1].year}, "
                         "out of sample)" + ("; plotted at the forecast date" if V.task != "vol_index" else ""), loc="left")
            a1.xaxis.set_major_locator(mdates.YearLocator(4))
            a1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            a2.legend(loc="upper right", frameon=False)
            a1.set_xlim(t[0], t[-1])
            a2.set_title(f"Zoom {z0:%b %Y} - {z1:%b %Y}:  {err}", loc="left")
            a2.xaxis.set_major_locator(mdates.MonthLocator())
            a2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
            fig.tight_layout()
            save(fig, mk.out(V.task), f"4_vs_models{V.tag}_{z0.year}")


# =====================================================================================================================
# PDV against GL (both experiments)
# =====================================================================================================================
def _pdv_rows(V):
    S = V.shapes_of(V.pdv)
    if S.empty:
        raise RuntimeError(f"needs the shapes of {V.pdv} (SHAPES = True in the run)")
    return S, shape_years(S)


def gl_vs_pdv(mk, V):
    """gl_vs_pdv<tag>: same-day effect of one return (left) and memory weights (right), PDV against GL direct"""
    S, use = _pdv_rows(V)
    Z, s_r = V.Z, V.s_r
    zs, lag = np.linspace(-5, 5, 201), np.arange(L)
    P = dict(resp=[], fm=[], fp=[], hm=[], hp=[], fall=[], rally=[])
    G = dict(resp=[], k1=[], k2=[], h1=[], h2=[], fall=[], rally=[])
    for y in use:
        resp, fm, fp = [], [], []
        for _, q in S[S["year"] == y].iterrows():                   # products f g are identified seed by seed
            g = np.interp(zs, Z, np.asarray(q["g"], float))
            m, p = np.asarray(q["fm"], float), np.asarray(q["fp"], float)
            resp.append(100 * np.where(zs < 0, m[0], p[0]) * g)
            c = np.interp(-3, Z, np.asarray(q["g"], float))
            fm.append(m * c)
            fp.append(p * c)
        resp, fm, fp = np.mean(resp, 0), np.mean(fm, 0), np.mean(fp, 0)
        P["resp"].append(resp); P["fm"].append(fm / fm[0]); P["fp"].append(fp / fm[0])
        P["hm"].append(half_lag(fm)); P["hp"].append(half_lag(fp))
        P["fall"].append(np.interp(-3, zs, resp)); P["rally"].append(np.interp(3, zs, resp))
        kp, b, R2b = mk.gl_fit(V, pd.Timestamp(f"{y}-01-01"), False)
        K1, K2 = gl.kernel(L, kp[0], kp[1]), gl.kernel(L, kp[2], kp[3])
        x = zs * s_r
        gresp = 100 * (b[1] * K1[0] * x + b[2] * (np.sqrt(R2b + K2[0] * x ** 2) - np.sqrt(R2b)))
        G["resp"].append(gresp); G["k1"].append(K1 / K1[0]); G["k2"].append(K2 / K2[0])
        G["h1"].append(half_lag(K1)); G["h2"].append(half_lag(K2))
        G["fall"].append(np.interp(-3, zs, gresp)); G["rally"].append(np.interp(3, zs, gresp))
    with plt.rc_context(STYLE_BIG):
        fig, (a, b_) = plt.subplots(1, 2, figsize=(13, 4.9))
        band(a, zs, P["resp"], C_PDV, V.pdv_label)
        band(a, zs, G["resp"], C_GL, "GL direct", ls="--")
        a.axhline(0, color="#999999", lw=0.8); a.axvline(0, color="#999999", lw=0.8)
        for s in (-1, 1):
            a.axvspan(3 * s, 5 * s, color="#eeeeee", lw=0, zorder=0)
        a.set_xlim(-5, 5)
        a.set_xlabel("today's return z (standard deviations)")
        a.set_ylabel("same-day effect\n(" + (f"{mk.vol} points" if V.task == "vol_index" else "vol points") + ")")
        a.set_title("How much one return counts", loc="left")
        a.legend(loc="upper right", frameon=False)
        a.text(0.40, 0.50, f"3 sd fall:  ELM {np.mean(P['fall']):+.1f},  GL {np.mean(G['fall']):+.1f}\n"
                           f"3 sd rally: ELM {np.mean(P['rally']):+.1f},  GL {np.mean(G['rally']):+.1f}",
               transform=a.transAxes, fontsize=13, va="bottom")
        x = lag + 1
        band(b_, x, P["fm"], C_PDV, f"{V.pdv_label} $f_-$ (falls)")
        band(b_, x, P["fp"], C_PDV2, f"{V.pdv_label} $f_+$ (rallies)", ls="--")
        band(b_, x, G["k1"], C_GL, "GL $K_1$ (trend)")
        band(b_, x, G["k2"], C_GL2, "GL $K_2$ (activity)", ls="--")
        b_.axhline(0, color="#999999", lw=0.8)
        b_.set_xscale("log"); b_.set_xticks([t + 1 for t in LAG_TICKS])
        b_.set_xticklabels(["same\nday", "1 wk", "1 mo", "3 mo", "1 yr", "4 yr"]); b_.minorticks_off()
        b_.set_xlim(1, L)
        b_.set_xlabel("how long ago the return happened")
        b_.set_ylabel("memory weight\n(same day = 1)")
        b_.set_title("How long it is remembered", loc="left")
        b_.legend(loc="upper right", frameon=False, fontsize=13)
        fig.suptitle(f"{mk.name}, {V.what}: {V.pdv_label} against GL direct (mean over refits {use[0]}-{use[-1]}; "
                     "band = 10-90% range)", x=0.01, ha="left", fontsize=15)
        fig.tight_layout()
        save(fig, mk.out(V.task), f"gl_vs_pdv{V.tag}")
    print(f"  half the weight within: ELM falls {med_lag(P['hm'])}, rallies {med_lag(P['hp'])}; "
          f"GL K1 {med_lag(G['h1'])}, K2 {med_lag(G['h2'])}")
    print(f"  3 sd fall / rally, same day: ELM {np.mean(P['fall']):+.2f} / {np.mean(P['rally']):+.2f}, "
          f"GL {np.mean(G['fall']):+.2f} / {np.mean(G['rally']):+.2f} (vol points)")


def impulse_gl_vs_pdv(mk, V, sizes=(3.0, 6.0), days=60):
    """impulse_gl_vs_pdv<tag>: effect of one 3 sd / 6 sd fall or rally on the forecast over the next `days` days:
    PDV 100 f(l) g(z); GL 100 [b1 K1(l) x + b2 (sqrt(R2 + K2(l) x^2) - sqrt(R2))], R2 at its training median"""
    sty = {V.pdv_label: (C_PDV, "-", 2.6), "GL direct": (C_GL, "--", 2.4), "Fall only PDV-GL": ("#5dade2", ":", 2.6)}
    S, use = _pdv_rows(V)
    ZP, s_r = V.Z, V.s_r
    lag = np.arange(days + 1)
    shocks = [(z, s) for z in sizes for s in (-1, 1)]
    C = {(m, z, s): [] for m in sty for z, s in shocks}

    def gl_effect(b, K1, K2, R2b, x, falls_only):
        trend = b[1] * K1 * (np.minimum(x, 0.0) if falls_only else x)
        return 100 * (trend + b[2] * (np.sqrt(R2b + K2 * x ** 2) - np.sqrt(R2b)))

    for y in use:
        acc = {k: [] for k in shocks}
        for _, q in S[S["year"] == y].iterrows():
            g = np.asarray(q["g"], float)
            for z, s in shocks:
                f = np.asarray(q["fm" if s < 0 else "fp"], float)[: days + 1]
                acc[(z, s)].append(100 * f * np.interp(s * z, ZP, g))
        for k in shocks:
            C[(V.pdv_label, *k)].append(np.mean(acc[k], 0))
        for m, fo in (("GL direct", False), ("Fall only PDV-GL", True)):
            kp, b, R2b = mk.gl_fit(V, pd.Timestamp(f"{y}-01-01"), fo)
            K1, K2 = gl.kernel(L, kp[0], kp[1])[: days + 1], gl.kernel(L, kp[2], kp[3])[: days + 1]
            for z, s in shocks:
                C[(m, z, s)].append(gl_effect(b, K1, K2, R2b, s * z * s_r, fo))
    notes = []
    with plt.rc_context(STYLE_BIG):
        fig, axes = plt.subplots(len(sizes), 2, figsize=(13, 4.3 * len(sizes)), sharex=True, squeeze=False)
        for i, z in enumerate(sizes):
            for j, s in enumerate((-1, 1)):
                ax = axes[i, j]
                for m, (col, ls, lw) in sty.items():
                    A = np.array(C[(m, z, s)])
                    mean = A.mean(0)
                    ax.fill_between(lag, np.percentile(A, 10, 0), np.percentile(A, 90, 0), color=col, alpha=0.13, lw=0)
                    ax.plot(lag, mean, ls, color=col, lw=lw, label=m)
                    below = np.where(mean <= mean[0] / 2)[0] if s < 0 else []
                    h = int(below[0]) if len(below) else None
                    if h is not None:
                        ax.plot([h], [mean[h]], "o", color=col, ms=8, zorder=5)
                    notes.append(f"  {z:g} sd {'fall ' if s < 0 else 'rally'} {m:16s}: {mean[0]:+5.1f} on the day, "
                                 f"{mean[5]:+5.1f} after 5 days, {mean[min(20, days)]:+5.1f} after 20"
                                 + (f", halved after {h} days" if h is not None else ""))
                ax.axhline(0, color="#999999", lw=0.8)
                ax.set_xlim(0, days)
                ax.set_title(f"One {z:g} sd {'fall' if s < 0 else 'rally'}", loc="left")
                if i == len(sizes) - 1:
                    ax.set_xlabel("trading days after the return")
            lo = min(a.get_ylim()[0] for a in axes[i]); hi = max(a.get_ylim()[1] for a in axes[i])
            for a in axes[i]:
                a.set_ylim(lo, hi)
            axes[i, 0].set_ylabel("effect on forecast\n(" + (f"{mk.vol} points" if V.task == "vol_index" else "vol points") + ")")
        axes[0, 0].legend(loc="upper right", frameon=False)
        fig.suptitle(f"{mk.name}, {V.what}: effect of one large return on the forecast (refits {use[0]}-{use[-1]}; "
                     f"dot = effect halved; band = 10-90% across years)", x=0.01, ha="left", fontsize=14)
        fig.tight_layout()
        save(fig, mk.out(V.task), f"impulse_gl_vs_pdv{V.tag}")
    print("\n".join(notes))


# =====================================================================================================================
# both tasks: PDV shapes and impulse responses (from the shapes stored in forecasts.pkl)
# =====================================================================================================================
def _shape_curves(rows, Z, split):
    gs, i0, ss, mem, memp = [], [], [], [], []
    late = "ELM late combination" in str(rows.iloc[0].get("model", ""))
    for _, q in rows.iterrows():
        if late:
            fg, fz, gg, bz = np.asarray(q["fg"], float), np.asarray(q["fz"], float), np.asarray(q["gg"], float), float(q["beta_z"])
            effective = fg[0] * gg + fz[0] * bz * Z
            scale = np.interp(-3, Z, effective)
            gs.append(effective / (scale if abs(scale) > 1e-12 else 1.0))
            i0.append(100 * effective)
            ss.append(100 * (fg.sum() * gg + fz.sum() * bz * Z))
            mg, mz = np.cumsum(np.abs(fg)), np.cumsum(np.abs(fz))
            mem.append(mg / mg[-1] if mg[-1] > 1e-12 else np.zeros_like(mg))
            memp.append(mz / mz[-1] if mz[-1] > 1e-12 else np.zeros_like(mz))
        else:
            g = np.asarray(q["g"], float)
            gs.append(g / (np.interp(-3, Z, g) or 1e-12))
            if split:
                fm, fp = np.asarray(q["fm"], float), np.asarray(q["fp"], float)
                i0.append(100 * np.where(Z < 0, fm[0], fp[0]) * g); ss.append(100 * np.where(Z < 0, fm.sum(), fp.sum()) * g)
                mem.append(np.cumsum(fm) / fm.sum()); memp.append(np.cumsum(fp) / fm.sum())
            else:
                f = np.asarray(q["f"], float)
                i0.append(100 * f[0] * g); ss.append(100 * f.sum() * g); mem.append(np.cumsum(f) / f.sum())
    return np.mean(gs, 0), np.mean(i0, 0), np.mean(ss, 0), np.mean(mem, 0), (np.mean(memp, 0) if (split or late) else None)


def shapes(pk, first_year=0, out=None):
    """shapes_<name>_<vix|h<h>>: f and g of every refit year; also shapes_<name>_summary.txt.
    Columns: g scaled so g(-3) = 1; lag-0 impact f(0) g(z); steady state sum f g(z); memory as cumulative weight.
    (Called by run_vol_index.py and run_realised_vol.py at the end of a run.)"""
    D = pickle.load(open(pk, "rb")); S = pd.DataFrame(D["shapes"]); Z = np.asarray(D["ZP"]); name = D["name"]
    out = out or os.path.join(os.path.dirname(os.path.abspath(pk)), "plots")
    os.makedirs(out, exist_ok=True)
    if S.empty:
        print("  no shapes stored"); return
    if "h" not in S:
        S["h"] = 0
    years = [y for y in sorted(S.year.unique()) if y >= first_year] or sorted(S.year.unique())
    k = int(np.ceil(len(years) / 8)); show = years[::k] + ([years[-1]] if years[-1] not in years[::k] else [])
    col = {y: plt.get_cmap("Blues")(0.35 + 0.65 * i / max(1, len(show) - 1)) for i, y in enumerate(show)}
    lines = ["lag-0 impact = vol points one day's return z adds to the next forecast; steady state = points added if every day had return z",
             "memory lag = lag within which half of the memory's total weight lies (split: falls / rallies)", ""]
    for h in sorted(S.h.unique()):
        models = [m for m in PDV_ALL if m in set(S[S.h == h].model) and m not in EXCLUDE]
        fig, axs = plt.subplots(len(models), 4, figsize=(22, 4.2 * len(models)), squeeze=False)
        for i, m in enumerate(models):
            split, late = "split" in m, "ELM late combination" in m
            for y in years:
                rows = S[(S.model == m) & (S.h == h) & (S.year == y)]
                if rows.empty:
                    continue
                gn, i0, ss, mem, memp = _shape_curves(rows, Z, split)
                half = lambda c: int(np.argmax(c >= 0.5 * c[-1]))
                weak = split and abs(memp[-1]) < 0.2
                if late:
                    hl = f"nonlinear {half(mem)}, signed {half(memp)}"
                else:
                    hl = (f"falls {half(mem)}, rallies " + ("weak" if weak else f"{half(memp / memp[-1])}")) if split else f"{half(mem)}"
                at = lambda c, z: np.interp(z, Z, c)
                lines.append(f"{'vol index' if h == 0 else f'h={h:2d}'}  {m:24s} {y}  a={100 * rows.a.mean():6.1f}  lag-0 impact z=-3 {at(i0, -3):+6.2f} "
                             f"z=+3 {at(i0, 3):+6.2f}  steady state z=-3 {at(ss, -3):+7.1f} z=+3 {at(ss, 3):+7.1f}  memory lag (days) {hl}")
                if y not in show:
                    continue
                for c_, cv in enumerate((gn, i0, ss)):
                    axs[i, c_].plot(Z, cv, color=col[y], lw=1.8, label=str(y))
                lg = np.arange(1, len(mem) + 1)
                axs[i, 3].plot(lg, mem, color=col[y], lw=1.8)
                if split or late:
                    axs[i, 3].plot(lg, memp, color=col[y], lw=1.4, ls="--")
            if late:
                titles = ("combined lag-0 response shape, scaled at z=-3", "lag-0 combined impact (vol pts)",
                          "steady-state combined impact (vol pts)", "normalized cumulative |kernel| mass (nonlinear solid, signed dashed)")
            else:
                titles = ("g, scaled so g(-3) = 1", "lag-0 impact f(0) g(z) (vol pts)", "steady state sum f . g(z) (vol pts)",
                          "memory: cumulative weight" + (" (falls solid, rallies dashed)" if split else ""))
            for c_, t in enumerate(titles):
                ax = axs[i, c_]; ax.grid(alpha=0.25); ax.axhline(0, color="#999", lw=0.6)
                ax.set_title(f"{m}: {t}" if c_ == 0 else t, loc="left", fontsize=10)
                if c_ < 3:
                    ax.set_xlim(-6, 6); ax.axvline(0, color="#999", lw=0.6); ax.set_xlabel("return z (sd of daily returns)")
            axs[i, 3].set_xscale("log"); axs[i, 3].set_xlabel("lag + 1 (trading days, log scale)")
            axs[i, 0].legend(fontsize=7.5, frameon=False, ncol=2)
        tgt = "the vol index" if h == 0 else f"next-{h}-day realised vol"
        fig.suptitle(f"{name}: ELM model shapes for {tgt}, one line per refit year (mean over neuron sets)", x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        save(fig, out, f"shapes_{name}_{'vix' if h == 0 else f'h{h}'}", pdf=False, dpi=100)
    open(os.path.join(out, f"shapes_{name}_summary.txt"), "w").write("\n".join(lines) + "\n")
    print("  saved", os.path.join(out, f"shapes_{name}_summary.txt"))


_COL_Z = {-3: "#b8461a", -1: "#f0a17d", 1: "#8fbcef", 3: "#1c5aa6"}         # falls warm, rallies cool
_INK, _MUTED, _GRID, _BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _pdv_effect(rows, Z, z, split, tau=None):
    """per row (seed x year): 100 f(l) g(z), l = 0..L-1 (or the curve over Z at lag tau when tau is given)"""
    out = []
    for _, q in rows.iterrows():
        if "ELM late combination" in str(q.get("model", "")):
            fg, fz, gg, bz = np.asarray(q["fg"], float), np.asarray(q["fz"], float), np.asarray(q["gg"], float), float(q["beta_z"])
            if tau is None:
                out.append(100 * (fg * float(np.interp(z, Z, gg)) + fz * bz * z))
            else:
                out.append(100 * (fg[tau] * gg + fz[tau] * bz * Z))
        else:
            g = np.asarray(q["g"], float)
            if tau is None:
                f = np.asarray(q["fm"] if (split and z < 0) else q["fp"] if split else q["f"], float)
                out.append(100 * f * float(np.interp(z, Z, g)))
            else:
                f = (np.where(Z < 0, float(np.asarray(q["fm"], float)[tau]), float(np.asarray(q["fp"], float)[tau])) if split
                     else float(np.asarray(q["f"], float)[tau]))
                out.append(100 * f * g)
    return np.array(out)


def impulse_pdv(pk, zs=(-3, -1, 1, 3), taus=(0, 1, 5, 21, 63, 252), out=None):
    """impulse_<name>_<vix|h<h>>: effect of one return of z sd on the PDV forecast l days later, f(l) g(z) (first 60
    days, all lags, and the return repeated every day); response_<name>_<vix|h<h>>: f(tau) g(z) against z by lag tau"""
    D = pickle.load(open(pk, "rb"))
    S = pd.DataFrame(D.get("shapes", []))
    if S.empty:
        raise RuntimeError("no shapes stored (SHAPES = True in the run)")
    Z, name = np.asarray(D["ZP"]), D["name"]
    out = out or os.path.join(os.path.dirname(os.path.abspath(pk)), "plots")
    os.makedirs(out, exist_ok=True)
    if "h" not in S:
        S["h"] = 0
    S = S[S.year.isin(shape_years(S))]
    yrs = sorted(S.year.unique())
    zz = (Z >= -5) & (Z <= 5)
    for h in sorted(S.h.unique()):
        models = [m for m in PDV_ALL if m in set(S[S.h == h].model) and m not in EXCLUDE]
        tgt = "the vol index" if h == 0 else f"next-{h}-day realised vol"
        tag = "vix" if h == 0 else f"h{h}"
        # ---- against the lag
        fig, axs = plt.subplots(len(models), 3, figsize=(20, 4.4 * len(models)), squeeze=False, facecolor=_BG)
        for i, m in enumerate(models):
            sub = S[(S.model == m) & (S.h == h)]; split = "split" in m
            for z in zs:
                per_year = np.array([_pdv_effect(sub[sub.year == y], Z, z, split).mean(0) for y in sorted(sub.year.unique())])
                mid, lo, hi = per_year.mean(0), np.percentile(per_year, 10, 0), np.percentile(per_year, 90, 0)
                lag = np.arange(len(mid))
                cum = np.cumsum(per_year, 1)
                cm, cl, ch = cum.mean(0), np.percentile(cum, 10, 0), np.percentile(cum, 90, 0)
                for k, (x, a, b_, c) in enumerate(((lag[:61], mid[:61], lo[:61], hi[:61]), (lag + 1, mid, lo, hi), (lag + 1, cm, cl, ch))):
                    ax = axs[i, k]
                    ax.fill_between(x, b_, c, color=_COL_Z.get(z, _MUTED), alpha=0.15, lw=0)
                    ax.plot(x, a, color=_COL_Z.get(z, _MUTED), lw=2, label=f"one return of {z:+g} sd")
            titles = ("effect of one return on the forecast l days later, f(l) g(z) (vol pts) - first 60 days",
                      "same, all lags (log scale)", "the return repeated every day for l days: sum f(k) g(z), k <= l (vol pts)")
            for k, t in enumerate(titles):
                ax = axs[i, k]; ax.set_facecolor(_BG); ax.grid(color=_GRID, lw=0.8); ax.axhline(0, color=_MUTED, lw=0.8)
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
                ax.set_title((f"{m}: " if k == 0 else "") + t, loc="left", fontsize=10, color=_INK)
                ax.set_xlabel("lag l (trading days)" if k == 0 else "lag l + 1 (trading days, log scale)", color=_MUTED)
                if k > 0:
                    ax.set_xscale("log")
            axs[i, 0].legend(frameon=False, fontsize=9)
        fig.suptitle(f"{name}: impulse response of the ELM model forecast of {tgt} to one return of size z (falls warm, rallies cool); "
                     f"line = mean over refit years {yrs[0]}-{yrs[-1]}, band = 10-90% across years", x=0.01, ha="left", color=_INK, fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        save(fig, out, f"impulse_{name}_{tag}", pdf=False, dpi=95, facecolor=_BG)
        # ---- against the return, by lag
        fig, axs = plt.subplots(len(models), len(taus), figsize=(3.6 * len(taus), 3.9 * len(models)), squeeze=False, facecolor=_BG)
        for i, m in enumerate(models):
            sub = S[(S.model == m) & (S.h == h)]; split = "split" in m
            for k, tau in enumerate(taus):
                per_year = np.array([_pdv_effect(sub[sub.year == y], Z, None, split, tau).mean(0) for y in sorted(sub.year.unique())])
                mid, lo, hi = per_year.mean(0), np.percentile(per_year, 10, 0), np.percentile(per_year, 90, 0)
                ax = axs[i, k]; ax.set_facecolor(_BG)
                for msk, c in ((zz & (Z <= 0), _COL_Z[-3]), (zz & (Z >= 0), _COL_Z[3])):
                    ax.fill_between(Z[msk], lo[msk], hi[msk], color=c, alpha=0.18, lw=0)
                    ax.plot(Z[msk], mid[msk], color=c, lw=2)
                ax.axhline(0, color=_MUTED, lw=0.8); ax.axvline(0, color=_MUTED, lw=0.6); ax.grid(color=_GRID, lw=0.8)
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
                ax.set_xlim(-5, 5)
                lab = {0: "today (lag 0)", 1: "1 day ago", 5: "1 week ago", 21: "1 month ago", 63: "3 months ago",
                       252: "1 year ago"}.get(tau, f"{tau} days ago")
                ax.set_title((f"{m}\n" if k == 0 else "\n") + f"return made {lab}", loc="left", fontsize=10, color=_INK)
                if i == len(models) - 1:
                    ax.set_xlabel("return z (sd of daily returns)", color=_MUTED)
            axs[i, 0].set_ylabel("effect on the forecast, f(tau) g(z) (vol pts)", color=_MUTED, fontsize=9)
        fig.suptitle(f"{name}: effect on today's forecast of {tgt} of one return of size z made tau days ago (falls warm, "
                     f"rallies cool); each panel has its own scale; line = mean over refit years {yrs[0]}-{yrs[-1]}, "
                     "band = 10-90% across years", x=0.01, ha="left", color=_INK, fontsize=11.5)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        save(fig, out, f"response_{name}_{tag}", pdf=False, dpi=95, facecolor=_BG)


# =====================================================================================================================
# both tasks: every model's forecasts, and the loss per year
# =====================================================================================================================
def predictions(pk, out=None):
    """vix_predictions_<name> / rv_predictions_<name>_h<h>: the target against every model in the run"""
    D = pickle.load(open(pk, "rb"))
    name, dates = D.get("name", "market"), pd.DatetimeIndex(pd.to_datetime(D["dates"]))
    out = out or os.path.join(os.path.dirname(os.path.abspath(pk)), "plots")
    os.makedirs(out, exist_ok=True)
    if D["kind"] == "vix":
        panels = [(None, 100 * np.asarray(D["v"], float), {m: 100 * np.asarray(f, float) for m, f in D["F"].items()},
                   "Actual volatility index", "Volatility index (points)", f"{name}: actual volatility index vs model predictions",
                   f"vix_predictions_{name}")]
    else:
        panels = [(h, 100 * np.sqrt(np.asarray(D["RV"][h], float)),
                   {m: 100 * np.sqrt(np.asarray(f, float)) for (m, hh), f in D["F"].items() if int(hh) == int(h)},
                   "Actual realised volatility", "Annualised realised volatility (%)",
                   f"{name}: actual realised volatility vs model predictions (h={h})", f"rv_predictions_{name}_h{h}")
                  for h in D["RV"]]
    for h, actual, F, alab, ylab, title, fn in panels:
        fig, ax = plt.subplots(figsize=(18, 7))
        ax.plot(dates, actual, color="black", linewidth=1.5, alpha=0.9, label=alab, zorder=10)
        for m, pred in F.items():
            if m in EXCLUDE:
                continue
            ax.plot(dates, pred, linewidth=1.0, alpha=0.85, label=m)
        ax.set_title(title, loc="left", fontsize=13)
        ax.set_xlabel("Date"); ax.set_ylabel(ylab); ax.grid(alpha=0.25)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9, frameon=False)
        fig.autofmt_xdate()
        fig.tight_layout()
        save(fig, out, fn, pdf=False, dpi=130)


def yearly(pk, out=None, rv_loss="qlike"):
    """yearly_rmse (vol index: RMSE in vol-index points) / yearly_qlike (realised vol: QLIKE, one panel per horizon):
    ELM split (realised vol: the first of RV_MAIN not in EXCLUDE), GL direct and Fall only PDV-GL, test years with >= 40 days"""
    D = pickle.load(open(pk, "rb"))
    kind = D["kind"]
    out = out or os.path.join(os.path.dirname(os.path.abspath(pk)), "plots")
    os.makedirs(out, exist_ok=True)
    have_all = set(D["F"]) if kind == "vix" else {m for m, _ in D["F"]}
    pdv = "ELM split" if kind == "vix" else next((m for m in RV_MAIN if m in have_all and m not in EXCLUDE), "ELM split")
    models = {pdv: (pdv, C_PDV, "-", "o"), "GL direct": ("GL direct", C_GL, "-", "s"),
              "Fall only PDV-GL": ("Fall only PDV-GL", "#7f7f7f", "--", None)}
    have = set(D["F"]) if kind == "vix" else {m for m, _ in D["F"]}
    if not set(models) <= have:
        raise RuntimeError(f"needs {', '.join(models)} in the run")
    years = pd.DatetimeIndex(D["dates"]).year.values

    def per_year(y, F, loss):
        ok = np.isfinite(y)
        for m in models:
            ok &= np.isfinite(F[m]) & (F[m] > 0 if loss == "qlike" else True)
        yrs = np.array([Y for Y in np.unique(years[ok]) if (ok & (years == Y)).sum() >= 40])
        return yrs, {m: np.array([np.mean(qlike(y[ok & (years == Y)], F[m][ok & (years == Y)])) if loss == "qlike"
                                  else np.sqrt(np.mean((F[m][ok & (years == Y)] - y[ok & (years == Y)]) ** 2)) for Y in yrs])
                     for m in models}

    def draw(ax, yrs, Ls, ylabel):
        for m, (lab, col, ls, mkr) in models.items():
            ax.plot(yrs, Ls[m], ls, color=col, marker=mkr, ms=2.5, lw=1.1 if mkr else 0.9, label=lab)
        ax.set_ylabel(ylabel); ax.set_xlim(yrs[0] - 0.5, yrs[-1] + 0.5); ax.set_ylim(0, None)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(axis="y", lw=0.4, color="#dddddd"); ax.set_axisbelow(True); ax.tick_params(length=2, width=0.5)

    with plt.rc_context(STYLE_PAPER):
        if kind == "vix":
            yrs, Ls = per_year(100 * D["v"], {m: 100 * D["F"][m] for m in models}, "rmse")
            fig, ax = plt.subplots(figsize=(3.4, 2.1))
            draw(ax, yrs, Ls, "RMSE (vol points)")
            ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=1.8, columnspacing=1.2)
            fn = "yearly_rmse"
            print(f"  {D['name']} vol index: {len(yrs)} test years ({yrs[0]}-{yrs[-1]}); ELM split lower RMSE than GL direct "
                  f"in {int(np.sum(Ls[pdv] < Ls['GL direct']))}")
        else:
            hs = sorted(D["RV"])
            fig, axes = plt.subplots(1, len(hs), figsize=(3.2 * len(hs), 2.3))
            for ax, h in zip(np.atleast_1d(axes), hs):
                if rv_loss == "qlike":
                    yrs, Ls = per_year(D["RV"][h], {m: D["F"][(m, h)] for m in models}, "qlike")
                    draw(ax, yrs, Ls, "QLIKE" if h == hs[0] else "")
                else:
                    yrs, Ls = per_year(100 * np.sqrt(np.maximum(D["RV"][h], 0)),
                                       {m: 100 * np.sqrt(np.maximum(D["F"][(m, h)], 0)) for m in models}, "rmse")
                    draw(ax, yrs, Ls, "RMSE (vol points)" if h == hs[0] else "")
                ax.set_title(f"next {h} day{'s' if h > 1 else ''}", fontsize=8, loc="left")
                print(f"  {D['name']} realised vol, h = {h}: {len(yrs)} test years ({yrs[0]}-{yrs[-1]}); ELM split lower "
                      f"{rv_loss.upper()} than GL direct in {int(np.sum(Ls[pdv] < Ls['GL direct']))}")
            np.atleast_1d(axes)[0].legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.08), handlelength=1.8,
                                          columnspacing=1.2)
            fn = "yearly_qlike" if rv_loss == "qlike" else "yearly_rmse"
        fig.tight_layout(pad=0.3)
        save(fig, out, fn, dpi=300, bbox_extra_artists=None)


# =====================================================================================================================
# interactive viewer (make_interactive.py: every market, both experiments, one HTML file)
# =====================================================================================================================
def interactive():
    """RESULTS/interactive_vol_index.html, built by make_interactive.py from the results in RESULTS"""
    import make_interactive as MI
    MI.RESULTS, MI.OUT = RESULTS, os.path.join(RESULTS, "interactive_vol_index.html")
    MI.main()


# =====================================================================================================================
# run
# =====================================================================================================================
def run(key):
    mk = Market(key)
    jobs = []
    for task in ("vol_index", "realised_vol"):
        if not mk.has(task):
            continue
        pk = mk.pk[task]
        jobs.append((f"{task}: 1_index_and_vol", lambda task=task: index_and_vol(mk, task)))
        try:
            vs = views(mk, task)
        except Exception as e:                                        # unreadable results: the per-file figures still run
            print(f"  {task}: cannot read the results ({e})")
            vs = []
        for V in vs:
            jobs += [(f"{task}: 3_f_and_g{V.tag}", lambda V=V: f_and_g(mk, V)),
                     (f"{task}: 4_vs_models{V.tag}", lambda V=V: vs_models(mk, V)),
                     (f"{task}: gl_vs_pdv{V.tag}", lambda V=V: gl_vs_pdv(mk, V)),
                     (f"{task}: impulse_gl_vs_pdv{V.tag}", lambda V=V: impulse_gl_vs_pdv(mk, V)),
                     (f"{task}: 2_gl_kernels{V.tag}", lambda V=V: gl_kernels(mk, V))]
        jobs += [(f"{task}: predictions", lambda pk=pk: predictions(pk)),
                 (f"{task}: yearly", lambda pk=pk: yearly(pk)),
                 (f"{task}: shapes", lambda pk=pk: shapes(pk)),
                 (f"{task}: impulse / response", lambda pk=pk: impulse_pdv(pk))]
    if not jobs:
        print(f"{key}: no results in {RESULTS}/{key}_vol_index or {RESULTS}/{key}_realised_vol"); return []
    failed, t0 = [], time.time()
    print(f"=== {mk.name} ({key}): {len(jobs)} figures", flush=True)
    for label, job in jobs:
        print(f"- {label}", flush=True)
        try:
            job()
        except Exception as e:                                        # one failed figure does not stop the others
            failed.append(label)
            print(f"  SKIPPED {label}: {type(e).__name__}: {e}")
            if os.environ.get("PLOT_DEBUG"):
                traceback.print_exc()
            plt.close("all")
    print(f"=== {key} done in {(time.time() - t0) / 60:.1f} min" + (f"; skipped: {', '.join(failed)}" if failed else ""), flush=True)
    return failed


if __name__ == "__main__":
    keys = sys.argv[1:]
    if not keys:
        raise SystemExit("usage: python plot.py <index> [<index> ...]   e.g. python plot.py sp500   "
                         f"(names in data/indices.csv: {', '.join(data.registry())})")
    for k in keys:
        run(k)
    print("- interactive viewer")
    try:
        interactive()
    except (Exception, SystemExit) as e:
        print(f"  SKIPPED interactive viewer: {e}")
