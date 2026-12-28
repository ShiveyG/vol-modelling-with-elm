"""
pdv/kernel_fit.py - shared estimation tools for the benchmark models (gl.py, arch_models.py, heston_models.py).

Most benchmarks have the form   target ~ D(theta) @ b :  a few nonlinear parameters theta (kernel shapes, a threshold,
...) and coefficients b that enter linearly. For given theta the b's are a bounded linear least squares, so the search
runs over theta only: Nelder-Mead on unconstrained u, mapped into box bounds by a logistic transform (log scale for
parameters that are positive and span orders of magnitude), from several starting points; the best fit is kept.
This is the same scheme as gl.fit_gl.

Variance models fitted to a VOLATILITY target y (vol index / 100) use weighted least squares on the variance:
    sum_t w_t^2 (s2_t - y_t^2)^2   with   w_t = 1 / (2 y_t)
Since s2 - y^2 = (s - y)(s + y) ~ 2 y (s - y), this is least squares on the volatility to first order, while the model
stays linear in its coefficients. Fitted to a VARIANCE target (realised variance) they use ordinary least squares.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import lsq_linear, minimize


class Box:
    """box bounds lo <= x <= hi, with optional log scale per coordinate; u (unconstrained) <-> x (inside the box)"""

    def __init__(self, lo, hi, log):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.log = np.asarray(log, bool)

    def to(self, u):
        s = 1 / (1 + np.exp(-np.clip(np.asarray(u, float), -50, 50)))
        x = self.lo + (self.hi - self.lo) * s
        lg = self.log
        x[lg] = np.exp(np.log(self.lo[lg]) + (np.log(self.hi[lg]) - np.log(self.lo[lg])) * s[lg])
        return x

    def frm(self, x):
        x = np.asarray(x, float)
        s = (x - self.lo) / (self.hi - self.lo)
        lg = self.log
        s[lg] = (np.log(x[lg]) - np.log(self.lo[lg])) / (np.log(self.hi[lg]) - np.log(self.lo[lg]))
        s = np.clip(s, 1e-6, 1 - 1e-6)
        return np.log(s / (1 - s))


def search(obj, box, starts, maxiter=1500):
    """minimise obj(theta) over the box from each start (Nelder-Mead); returns the best theta"""
    best = min((minimize(lambda u: obj(box.to(u)), box.frm(s), method="Nelder-Mead",
                         options={"xatol": 1e-4, "fatol": 1e-14, "maxiter": maxiter}) for s in starts),
               key=lambda res: res.fun)
    return box.to(best.x)


def lsq(D, y, w=None, lb=None, ub=None):
    """bounded (weighted) linear least squares: min sum (w (y - D b))^2, lb <= b <= ub"""
    k = D.shape[1]
    lb = np.full(k, -np.inf) if lb is None else np.asarray(lb, float)
    ub = np.full(k, np.inf) if ub is None else np.asarray(ub, float)
    if w is not None:
        D, y = D * w[:, None], y * w
    if np.all(np.isinf(lb)) and np.all(np.isinf(ub)):
        return np.linalg.lstsq(D, y, rcond=None)[0]
    return lsq_linear(D, y, bounds=(lb, ub), method="bvls" if k <= 8 else "trf").x


VAR_FLOOR = 1e-6                      # floor on a fitted variance before its square root (vol 0.1%)


def var_fit(D, y, space, lb=None, ub=None, irls=2):
    """coefficients b of a variance model s2 = D b, and its loss, for the training rows D (target y = y[idx]):
      'var'  ordinary least squares on the variance target y; loss = mean (y - D b)^2
      'vol'  least squares on the volatility target y: weighted least squares on y^2 with weights 1/(2y), then `irls`
             reweighting steps with the exact weights 1/(s + y), s = sqrt(D b) (since s2 - y^2 = (s - y)(s + y));
             loss = mean (sqrt(max(D b, floor)) - y)^2, the volatility MSE itself"""
    if space == "var":
        b = lsq(D, y, None, lb, ub)
        return b, float(np.mean((y - D @ b) ** 2))
    y2, w = y ** 2, 1.0 / (2.0 * np.maximum(y, 1e-4))
    b = lsq(D, y2, w, lb, ub)
    for _ in range(irls):
        s = np.sqrt(np.maximum(D @ b, VAR_FLOOR))
        b = lsq(D, y2, 1.0 / (s + y), lb, ub)
    return b, float(np.mean((np.sqrt(np.maximum(D @ b, VAR_FLOOR)) - y) ** 2))


def lag_matrix(x, rows, L):
    """matrix with column l = x[t - l] (l = 0 .. L-1) for t in rows; days before the start count as 0"""
    xp = np.concatenate([np.zeros(L - 1), np.asarray(x, float)])
    return sliding_window_view(xp, L)[np.asarray(rows)][:, ::-1]
