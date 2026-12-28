"""
stat_tests/common.py - shared pieces of the forecast-comparison tests: reading results, losses, subsets of days,
the HAC variance and the stationary bootstrap.

A results file is results/<index>_realised_vol/forecasts.pkl or results/<index>_vol_index/forecasts.pkl (written by the
runners). Each is turned into one or more CASES: one per horizon for realised vol, one for the vol index. A case holds
the target y, the forecasts F[model] on the same days, the losses to use, the HAC lag length and the bootstrap block.

Losses (realised vol; F = variance forecast, y = realised variance):
  QLIKE    y/F - log(y/F) - 1        robust to noise in the realised-variance proxy (Patton 2011)   <- headline
  MSE-var  (y - F)^2                 robust (Patton 2011)
  MSE-vol  (sqrt y - sqrt F)^2       common, not robust to a noisy proxy
  MAE-vol  |sqrt y - sqrt F|         common, not robust
Losses (vol index; y and F in vol-index points):
  MSE      (F - y)^2                 <- headline (the models are fitted by least squares)
  MAE      |F - y|
"""
import glob, os, pickle
import numpy as np
import pandas as pd

FL = (1e-4) ** 2 * 252                       # floor on realised variance inside QLIKE (days with no move)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

LOSSES_RV = {
    "QLIKE": lambda y, f: np.maximum(y, FL) / f - np.log(np.maximum(y, FL) / f) - 1,
    "MSE-var": lambda y, f: (y - f) ** 2,
    "MSE-vol": lambda y, f: (np.sqrt(y) - np.sqrt(f)) ** 2,
    "MAE-vol": lambda y, f: np.abs(np.sqrt(y) - np.sqrt(f)),
}
LOSSES_VIX = {"MSE": lambda y, f: (f - y) ** 2, "MAE": lambda y, f: np.abs(f - y)}

# the PDV model each test focuses on (first one present), and the benchmarks it is compared with
MAIN_PDV = ("ELM split", "ELM rank 1")
REFS = ("Fall only PDV-GL", "GL direct",                      # first one present: the reference of the yearly heatmap
        "GL 4-factor", "Threshold EWMA Heston", "EGARCH", "LHAR", "Quadratic rough Heston")   # skipped when not in the run

# models to leave out of every test (default: none). Without editing: environment variable EXCLUDE_MODELS, names
# separated by ";" ("none" = leave nothing out).
EXCLUDE = ()
_env = os.environ.get("EXCLUDE_MODELS")
if _env is not None:
    EXCLUDE = () if _env.strip().lower() in ("", "none") else tuple(m.strip() for m in _env.split(";") if m.strip())


def result_files(args=()):
    """the forecasts.pkl files named on the command line, else every results/*/forecasts.pkl"""
    return list(args) or sorted(glob.glob(os.path.join(ROOT, "results", "*", "forecasts.pkl")))


def out_dir(pk):
    d = os.path.join(os.path.dirname(os.path.abspath(pk)), "tests")
    os.makedirs(d, exist_ok=True)
    return d


def cases(pk, naive=False):
    """one dict per horizon (realised vol) or one for the vol index:
    name, h, kind, label, dates, y, F {model: forecast}, level (vol index at the forecast, NaN where missing),
    losses, main loss, HAC lags, bootstrap block length.
    naive=True adds 'past h-day vol (naive)': the realised variance of the last h days as the forecast (realised vol only)."""
    D = pickle.load(open(pk, "rb"))
    dates = pd.DatetimeIndex(D["dates"])
    out = []
    if D["kind"] == "rv":
        for h in sorted(D["RV"]):
            y = np.asarray(D["RV"][h], float)
            F = {m: np.asarray(D["F"][(m, h)], float) for m in D["cfg"]["models"] if (m, h) in D["F"] and m not in EXCLUDE}
            if naive:
                F[f"past {h}-day vol (naive)"] = np.maximum(np.r_[np.full(h, np.nan), y[:-h]], FL)
            out.append(dict(name=D["name"], kind="rv", h=h, label=f"{D['name']}, next {h} days", dates=dates, y=y, F=F,
                            level=np.asarray(D["vix"], float), losses=LOSSES_RV, main="QLIKE", lags=h + 5, block=max(10, 2 * h)))
    else:
        y = 100 * np.asarray(D["v"], float)
        F = {m: 100 * np.asarray(D["F"][m], float) for m in D["cfg"]["models"] if m not in EXCLUDE}
        out.append(dict(name=D["name"], kind="vix", h=0, label=f"{D['name']}, vol index", dates=dates, y=y, F=F, level=y,
                        losses=LOSSES_VIX, main="MSE", lags=22, block=22))
    return out


def common_days(c):
    """days where the target and every forecast exist"""
    return np.isfinite(c["y"]) & np.all([np.isfinite(f) for f in c["F"].values()], 0)


def subsets(c, min_days=100):
    """subsets of the common days: all, to 2012, 2013 on, by vol-index level at the forecast, 2020-2022"""
    ok, yr, lv = common_days(c), c["dates"].year, np.nan_to_num(c["level"], nan=-1.0)
    S = {"all days": ok, "to 2012": ok & (yr <= 2012), "2013 on": ok & (yr >= 2013),
         "vol index >= 30": ok & (lv >= 30), "vol index < 15": ok & (lv >= 0) & (lv < 15), "2020-2022": ok & (yr >= 2020) & (yr <= 2022)}
    return {k: s for k, s in S.items() if s.sum() >= min_days}


def main_pdv(c):
    return next((m for m in MAIN_PDV if m in c["F"]), None)


def hac_var(d, lags):
    """long-run variance of the mean of d: Newey-West with Bartlett weights"""
    u = d - d.mean(); n = len(d); s = u @ u / n
    for k in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return s / n


def dm_t(d, lags):
    """Diebold-Mariano t of mean(d), d = loss difference"""
    v = hac_var(d, lags)
    return d.mean() / np.sqrt(v) if v > 0 else np.nan


def stationary_indices(n, mean_block, rng, n_draws):
    """n_draws x n index matrix of the stationary bootstrap (Politis-Romano): blocks of random (geometric) length with
    the given mean, wrapped around the end of the sample"""
    p = 1.0 / mean_block
    idx = np.empty((n_draws, n), np.int64)
    idx[:, 0] = rng.integers(0, n, n_draws)
    new = rng.random((n_draws, n)) < p
    jump = rng.integers(0, n, (n_draws, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], jump[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def bootstrap_means(L, IX, chunk=100):
    """B x K bootstrap means of the columns of L (n x K) for the index draws IX (B x n)"""
    return np.vstack([L[IX[s:s + chunk]].mean(1) for s in range(0, len(IX), chunk)])


def write(pk, stem, text, table=None):
    d = out_dir(pk)
    open(os.path.join(d, f"{stem}.txt"), "w").write(text + "\n")
    if table is not None:
        table.to_csv(os.path.join(d, f"{stem}.csv"), index=False)
    print(text)
    print(f"-> {os.path.join(d, stem)}.txt")
