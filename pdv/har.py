"""
pdv/har.py - HAR with leverage (LHAR; Corsi and Reno 2012), from daily returns.

  realised variance (forecast of RV(t, h)):
      RV(t, h) = c + bd RVd_t + bw RVw_t + bm RVm_t + gd Nd_t + gw Nw_t + gm Nm_t
  vol index (explain the index on day t):
      sigma_t  = c + bd sqrt(RVd_t) + bw sqrt(RVw_t) + bm sqrt(RVm_t) + gd Nd_t + gw Nw_t + gm Nm_t

  RVd = 252 r_t^2,  RVw / RVm = 252 x mean of r^2 over the last 5 / 22 days (up to and including day t)
  Nd  = min(r_t, 0), Nw / Nm = mean of min(r, 0) over the last 5 / 22 days: the leverage terms (falls only)
Ordinary least squares on the training days, as for the HAR benchmark in backtest.py.
"""
import numpy as np


def _trailing_mean(x, n):
    T = len(x)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(T, np.nan)
    t = np.arange(n - 1, T)
    out[t] = (cs[t + 1] - cs[t + 1 - n]) / n
    return out


def lhar_design(r, space):
    """T x 7 design: space 'var' (realised-variance target) or 'vol' (volatility target); NaN in the first 21 rows"""
    rvd, rvw, rvm = 252 * r ** 2, 252 * _trailing_mean(r ** 2, 5), 252 * _trailing_mean(r ** 2, 22)
    neg = np.minimum(r, 0)
    nd, nw, nm = neg, _trailing_mean(neg, 5), _trailing_mean(neg, 22)
    if space == "vol":
        rvd, rvw, rvm = np.sqrt(rvd), np.sqrt(rvw), np.sqrt(rvm)
    elif space != "var":
        raise ValueError(f"space = {space!r}: use 'vol' or 'var'")
    return np.column_stack([np.ones(len(r)), rvd, rvw, rvm, nd, nw, nm])


def fit_lhar(r, y, idx, space):
    """OLS of y[idx] on the LHAR design. Returns (fitted value for every day of r, coefficients)."""
    X = lhar_design(r, space)
    ii = idx[np.all(np.isfinite(X[idx]), 1) & np.isfinite(y[idx])]
    b = np.linalg.lstsq(X[ii], y[ii], rcond=None)[0]
    return X @ b, b
