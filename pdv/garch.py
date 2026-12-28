"""
pdv/garch.py - GARCH-family benchmarks.

1. 'GJR recalibrated' (unchanged; realised vol only; needs the `arch` package, pip install arch)
    r_{t+1} = sigma_t e_{t+1},  sigma^2_{t+1} = w + (a + g 1[r_t < 0]) r_t^2 + b sigma^2_t,  e ~ Student-t
   Estimated by quasi maximum likelihood on the daily returns of the training window (parameters fixed afterwards), then
   recalibrated to each horizon: RV(t, h) = c0 + c1 * 252 sigma_t^2 by OLS on the training days.

2. 'GJR-GARCH', 'EGARCH', 'APARCH' (vol index and realised vol; numpy / scipy only, no `arch` needed)
   Student-t (unit variance) errors, maximum likelihood on all daily returns before the refit day, parameters fixed for
   the test year. Returns in percent inside the estimation (as `arch` does).
     GJR-GARCH (Glosten, Jagannathan and Runkle 1993)
         s2_{t+1} = w + (a + g 1[r_t < 0]) r_t^2 + b s2_t
     EGARCH (Nelson 1991): log variance, responds to |e| (not e^2) plus a sign term
         log s2_{t+1} = w + a (|e_t| - E|e|) + g e_t + b log s2_t,   e_t = r_t / s_t
     APARCH (Ding, Granger and Engle 1993): the power d on returns is estimated (d = 2: a GJR-type model)
         s_{t+1}^d = w + a (|r_t| - g r_t)^d + b s_t^d
   From the one-day variance the model's EXPECTED AVERAGE VARIANCE over the next n days is computed (a 'GARCH-implied'
   volatility): n = 21 trading days for the vol index (a 30-day index), n = h for realised vol over the next h days.
     GJR:    exact,          E_t s2_{t+k} = m + p^(k-1) (s2_{t+1} - m),   p = a + g/2 + b,  m = w / (1 - p)
     APARCH: in s^d,         E_t s^d_{t+k} = q + y^(k-1) (s^d_{t+1} - q), y = a kappa + b, kappa = E(|e| - g e)^d,
             then averaged as (E s^d)^(2/d)                              (approximation: Jensen term ignored)
     EGARCH: in log s2,      E_t log s2_{t+k} = mu + b^(k-1) (log s2_{t+1} - mu),  then averaged as exp(.)
                                                                          (approximation: Jensen term ignored)
   That average is mapped to the target by a linear recalibration fitted on the training days (backtest.py), which
   also absorbs the variance risk premium of a vol index and the Jensen terms of the approximations:
     vol index:     (index / 100)^2  ~ c0 + c1 * 252 A_t     (weighted least squares on the variance, c1 >= 0)
     realised vol:  RV(t, h)         ~ c0 + c1 * 252 A_t(h)  (ordinary least squares, as for 'GJR recalibrated')
"""
import numpy as np
from scipy.signal import lfilter
from scipy.special import gammaln

from .kernel_fit import Box, search

VOL_INDEX_DAYS = 21                    # a 30-calendar-day vol index ~ 21 trading days


def gjr_daily_variance(r, s0, n_train):
    """annualised one-day-ahead variance 252 sigma_t^2 for every day t >= s0 - 1 (forecast of r_{t+1} made at t), from a
    GJR(1,1) with Student-t errors fitted on r[s0 : s0 + n_train]; NaN before s0 - 1"""
    from arch import arch_model
    y = 100 * np.asarray(r[s0:], float)                         # arch works in percent
    am = arch_model(y, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False)
    res = am.fit(last_obs=n_train, disp="off")
    cv = np.asarray(am.fix(res.params).conditional_volatility) / 100
    sig = np.full(len(r), np.nan)
    sig[s0 - 1:len(r) - 1] = cv
    return 252 * sig ** 2


# =====================================================================================================================
# GJR-GARCH, EGARCH, APARCH with Student-t errors (no `arch` needed)
# =====================================================================================================================
_SPECS = {   # parameter names, box bounds (lo, hi, log scale), starting points; returns in percent
    "gjr":    (("w", "a", "g", "b", "nu"),
               ([1e-4, 0.0, -0.2, 0.0, 2.1], [5.0, 0.5, 0.6, 0.9999, 60.0], [True, False, False, False, True]),
               [[0.02, 0.02, 0.12, 0.88, 7.0], [0.05, 0.05, 0.08, 0.85, 10.0]]),
    "egarch": (("w", "a", "g", "b", "nu"),
               ([-2.0, 0.0, -1.0, 0.0, 2.1], [2.0, 1.0, 1.0, 0.9999, 60.0], [False, False, False, False, True]),
               [[0.0, 0.12, -0.10, 0.98, 7.0], [0.0, 0.20, -0.05, 0.95, 10.0]]),
    "aparch": (("w", "a", "g", "b", "d", "nu"),
               ([1e-4, 0.0, -0.99, 0.0, 0.3, 2.1], [5.0, 0.5, 0.99, 0.9999, 3.0, 60.0], [True] + [False] * 4 + [True]),
               [[0.02, 0.07, 0.6, 0.92, 1.2, 7.0], [0.03, 0.05, 0.4, 0.90, 2.0, 10.0]]),
}


def t_loglik(x, s2, nu):
    """log density of x with variance s2 under a Student-t with nu degrees of freedom, scaled to unit variance"""
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2)) - 0.5 * np.log(s2)
            - (nu + 1) / 2 * np.log1p(x ** 2 / ((nu - 2) * s2)))


def abs_moment(d, nu):
    """E|e|^d for a unit-variance Student-t (needs nu > d)"""
    return np.exp(d / 2 * np.log(nu - 2) + gammaln((d + 1) / 2) + gammaln((nu - d) / 2) - 0.5 * np.log(np.pi) - gammaln(nu / 2))


def _variance_path(kind, th, x, s2_0):
    """conditional variance (percent^2) of x[0..n-1] and one step beyond: array of length n + 1, s2[k] = Var(x_k | x_<k)"""
    n = len(x)
    if kind == "gjr":
        w, a, g, b = th[:4]
        drive = w + (a + g * (x < 0)) * x ** 2
        s2 = np.empty(n + 1); s2[0] = s2_0
        s2[1:] = lfilter([1.0], [1.0, -b], drive, zi=[b * s2_0])[0]
        return s2
    if kind == "aparch":
        w, a, g, b, d = th[:5]
        drive = w + a * (np.abs(x) - g * x) ** d
        q = np.empty(n + 1); q[0] = s2_0 ** (d / 2)
        q[1:] = lfilter([1.0], [1.0, -b], drive, zi=[b * q[0]])[0]
        return np.maximum(q, 1e-300) ** (2 / d)
    if kind == "egarch":
        w, a, g, b, nu = th
        Ea = abs_moment(1.0, nu)
        ls = np.empty(n + 1); ls[0] = np.log(s2_0)
        xl, l = x.tolist(), ls[0]
        for k in range(n):                                       # nonlinear in s: a plain recursion
            e = xl[k] * np.exp(-0.5 * l)
            l = w + a * (abs(e) - Ea) + g * e + b * l
            l = 50.0 if l > 50.0 else (-50.0 if l < -50.0 else l)
            ls[k + 1] = l
        return np.exp(ls)
    raise ValueError(kind)


def _persistence(kind, th):
    if kind == "gjr":
        return th[1] + th[2] / 2 + th[3]
    if kind == "aparch":
        a, g, b, d, nu = th[1], th[2], th[3], th[4], th[5]
        return a * ((1 - g) ** d + (1 + g) ** d) / 2 * abs_moment(d, nu) + b
    return th[3]                                                 # egarch: |b| < 1


class GarchFit:
    """a fitted model: params (dict), var_next[t] = variance of r_{t+1} given returns up to t (daily, decimal),
    avg_variance(n) = expected average daily variance over the next n days, annualised (x 252)"""

    def __init__(self, kind, th, r, s2_0):
        self.kind, self.th = kind, np.asarray(th, float)
        self.params = dict(zip(_SPECS[kind][0], self.th))
        x = 100 * np.asarray(r[1:], float)                        # r[0] is not a return (the series starts at 0)
        self.s2 = _variance_path(kind, self.th, x, s2_0)          # s2[t] = Var(r_{t+1} | up to t), percent^2, t = 0..T-1
        self.var_next = self.s2 / 1e4

    def avg_variance(self, n):
        k = np.arange(n)[:, None]                                 # k = 0 .. n-1  <->  days t+1 .. t+n
        th, s2 = self.th, self.s2[None, :]
        if self.kind == "gjr":
            p = _persistence("gjr", th); m = th[0] / (1 - p)
            path = m + p ** k * (s2 - m)
        elif self.kind == "aparch":
            d, y = th[4], _persistence("aparch", th); q = th[0] / (1 - y)
            path = np.maximum(q + y ** k * (s2 ** (d / 2) - q), 1e-300) ** (2 / d)
        else:
            b = th[3]; mu = th[0] / (1 - b)
            path = np.exp(mu + b ** k * (np.log(s2) - mu))
        return 252 * path.mean(0) / 1e4


def fit_garch(r, R0, kind):
    """maximum likelihood on r[1 : R0] (all returns before the refit day R0); returns a GarchFit for every day of r"""
    _, (lo, hi, lg), st = _SPECS[kind]
    x = 100 * np.asarray(r[1:R0], float)
    s2_0 = float(np.var(x))                                       # start of the recursion: the sample variance
    box = Box(lo, hi, lg)

    def obj(th):
        if _persistence(kind, th) >= 0.9999:
            return 1e6
        if kind == "aparch" and th[5] <= th[4] + 0.05:            # E|e|^d must exist
            return 1e6
        s2 = _variance_path(kind, th, x, s2_0)[:-1]
        if not np.all(np.isfinite(s2)) or np.any(s2 <= 0):
            return 1e6
        return -np.mean(t_loglik(x, s2, th[-1]))

    th = search(obj, box, st, maxiter=4000)
    return GarchFit(kind, th, r, s2_0)


GARCH_MODELS = {"GJR-GARCH": "gjr", "EGARCH": "egarch", "APARCH": "aparch"}
