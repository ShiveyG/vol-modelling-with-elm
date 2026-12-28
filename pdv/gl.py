"""
pdv/gl.py - the Guyon-Lekeufack benchmark                                                                     [E21]

    sigma_t = b0 + b1 R1_t + b2 sqrt(R2_t),   R1_t = sum_l K1(l) x_{t-l},   R2_t = sum_l K2(l) r_{t-l}^2
    K(l) = (l / 252 + delta)^(-alpha), scaled so that sum_l K(l) / 252 = 1   (time-shifted power law)
    GL direct:     x = r              Fall only PDV-GL (this work, not in Guyon-Lekeufack):  x = min(r, 0)  (only falls move the trend term)
    Sign restrictions as in Guyon-Lekeufack: b1 <= 0 (falls raise vol), b2 >= 0.

Variants (below fit_gl): GL activity only (Guyon-Lekeufack's Linear(Sigma)) and the GL 4-factor model (two-exponential
kernels), fitted the same way.

Estimation: least squares on the training days. For given kernel parameters (alpha1, delta1, alpha2, delta2) the b's are
a (sign-constrained) linear least squares, so the search runs over the 4 kernel parameters only (Nelder-Mead, inside
bounds through a logistic transform), from 6 starting points; the best fit is kept.
"""
import numpy as np
from scipy.optimize import lsq_linear, minimize
from scipy.signal import fftconvolve

BOUNDS = np.array([[0.1, 8.0], [1e-4, 1.0], [0.1, 8.0], [1e-4, 1.0]])   # alpha1, delta1, alpha2, delta2


def kernel(L, alpha, delta):
    k = (np.arange(L) / 252 + delta) ** -alpha
    return k / (k.sum() / 252)


def causal_conv(x, k):
    """y_t = sum_{l=0}^{len(k)-1} k_l x_{t-l}: uses x up to day t only"""
    return fftconvolve(x, k)[: len(x)]


def to_params(u):
    """unconstrained u -> kernel parameters inside BOUNDS (deltas on a log scale)"""
    s = 1 / (1 + np.exp(-np.asarray(u)))
    lo, hi = BOUNDS[:, 0], BOUNDS[:, 1]
    kp = lo + (hi - lo) * s
    for i in (1, 3):
        kp[i] = np.exp(np.log(lo[i]) + (np.log(hi[i]) - np.log(lo[i])) * s[i])
    return kp


def from_params(kp):
    lo, hi = BOUNDS[:, 0], BOUNDS[:, 1]
    s = (np.asarray(kp, float) - lo) / (hi - lo)
    for i in (1, 3):
        s[i] = (np.log(kp[i]) - np.log(lo[i])) / (np.log(hi[i]) - np.log(lo[i]))
    s = np.clip(s, 1e-6, 1 - 1e-6)
    return np.log(s / (1 - s))


def starts(n=6, seed=0):
    """four typical kernel settings plus random ones inside the bounds"""
    st = [[1.0, 0.02, 1.5, 0.05], [0.7, 0.005, 2.0, 0.1], [1.5, 0.05, 1.2, 0.02], [2.0, 0.01, 1.6, 0.05]]
    rng = np.random.default_rng(seed)
    while len(st) < n:
        st.append([rng.uniform(0.3, 4), np.exp(rng.uniform(np.log(1e-3), np.log(0.3))),
                   rng.uniform(0.3, 4), np.exp(rng.uniform(np.log(1e-3), np.log(0.3)))])
    return [np.array(s) for s in st[:n]]


def fit_gl(r, y, idx, falls_only, L=1000, n_starts=6):
    """Fit on days idx (target y[idx]); returns (sigma for every day of r, kernel parameters, b).
    Only returns up to the last training day enter the fit."""
    def design(kp, x):
        x1 = np.minimum(x, 0) if falls_only else x
        R1 = causal_conv(x1, kernel(L, kp[0], kp[1]))
        R2 = causal_conv(x ** 2, kernel(L, kp[2], kp[3]))
        return np.column_stack([np.ones(len(x)), R1, np.sqrt(np.maximum(R2, 0) + 1e-12)])

    def coef(D, yy):                                   # b1 <= 0, b2 >= 0
        return lsq_linear(D, yy, bounds=([-np.inf, -np.inf, 0.0], [np.inf, 0.0, np.inf])).x

    r_fit = r[: idx.max() + 1]

    def obj(u):
        D = design(to_params(u), r_fit)[idx]
        return np.mean((y[idx] - D @ coef(D, y[idx])) ** 2)

    best = min((minimize(obj, from_params(s), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-12, "maxiter": 1500})
                for s in starts(n_starts)), key=lambda res: res.fun)
    kp = to_params(best.x)
    b = coef(design(kp, r_fit)[idx], y[idx])
    return design(kp, r) @ b, kp, b


# =====================================================================================================================
# variants of the GL model from Guyon and Lekeufack (2023): activity only ("Linear(Sigma)") and the 4-factor model
# =====================================================================================================================
#
#   GL activity only   sigma_t = b0 + b2 sqrt(R2_t)                         (their Linear(Sigma): no trend term)
#                      R2 with the time-shifted power-law kernel above; b2 >= 0; 2 kernel parameters
#   GL 4-factor        sigma_t = b0 + b1 R1_t + b2 sqrt(R2_t)               (their 4-factor Markovian PDV model)
#                      both kernels are mixtures of two exponentials (time in years, l / 252):
#                      K(l) = (1 - theta) lam0 exp(-lam0 l / 252) + theta lam1 exp(-lam1 l / 252),  lam0 > lam1
#                      so R1 and R2 are each a combination of two exponentially weighted moving averages (4 factors);
#                      b1 <= 0, b2 >= 0; 6 kernel parameters (lam0, lam1, theta for each kernel)
# Kernels are scaled like the power-law kernel (sum_l K(l) / 252 = 1) and cut at L days, as for GL direct.
# Fitted like GL direct: least squares on the volatility target, b's by sign-constrained linear least squares for given
# kernel parameters, Nelder-Mead over the kernel parameters from several starts.

EXP2_BOX = dict(lo=[1.0, 0.1, 0.0], hi=[1000.0, 100.0, 1.0], log=[True, True, False])   # lam0, lam1 (per year), theta


def exp2_kernel(L, lam0, lam1, theta):
    """two-exponential kernel, scaled so that sum_l K(l) / 252 = 1 (the order of lam0, lam1 does not matter)"""
    t = np.arange(L) / 252
    k = (1 - theta) * lam0 * np.exp(-lam0 * t) + theta * lam1 * np.exp(-lam1 * t)
    return k / (k.sum() / 252)


def _gl_design(r, K1, K2, trend=True, falls_only=False):
    cols = [np.ones(len(r))]
    if trend:
        cols.append(causal_conv(np.minimum(r, 0) if falls_only else r, K1))
    cols.append(np.sqrt(np.maximum(causal_conv(r ** 2, K2), 0) + 1e-12))
    return np.column_stack(cols)


def fit_gl_activity(r, y, idx, L=1000, n_starts=4):
    """GL activity only (Linear(Sigma)): sigma_t = b0 + b2 sqrt(R2_t), power-law kernel.
    Returns (sigma for every day of r, kernel parameters (alpha2, delta2), b = (b0, b2))."""
    from .kernel_fit import Box, lsq, search
    box = Box(BOUNDS[2:, 0], BOUNDS[2:, 1], [False, True])
    r_fit, yy = r[: idx.max() + 1], y[idx]
    lb, ub = [-np.inf, 0.0], [np.inf, np.inf]

    def obj(kp):
        D = _gl_design(r_fit, None, kernel(L, kp[0], kp[1]), trend=False)[idx]
        return np.mean((yy - D @ lsq(D, yy, lb=lb, ub=ub)) ** 2)

    kp = search(obj, box, [s[2:] for s in starts(n_starts)])
    K2 = kernel(L, kp[0], kp[1])
    b = lsq(_gl_design(r_fit, None, K2, trend=False)[idx], yy, lb=lb, ub=ub)
    return _gl_design(r, None, K2, trend=False) @ b, kp, b


def fit_gl4(r, y, idx, L=1000, falls_only=False, n_starts=4):
    """GL 4-factor model: sigma_t = b0 + b1 R1_t + b2 sqrt(R2_t) with two-exponential kernels.
    Returns (sigma for every day of r, kernel parameters (lam10, lam11, theta1, lam20, lam21, theta2), b)."""
    from .kernel_fit import Box, lsq, search
    lo, hi, lg = EXP2_BOX["lo"] * 2, EXP2_BOX["hi"] * 2, EXP2_BOX["log"] * 2
    box = Box(lo, hi, lg)
    r_fit, yy = r[: idx.max() + 1], y[idx]
    lb, ub = [-np.inf, -np.inf, 0.0], [np.inf, 0.0, np.inf]

    def kernels(kp):
        return exp2_kernel(L, *kp[:3]), exp2_kernel(L, *kp[3:])

    def obj(kp):
        D = _gl_design(r_fit, *kernels(kp), falls_only=falls_only)[idx]
        return np.mean((yy - D @ lsq(D, yy, lb=lb, ub=ub)) ** 2)

    st = [[60.0, 10.0, 0.4, 20.0, 3.0, 0.5], [100.0, 5.0, 0.3, 40.0, 1.0, 0.4],
          [30.0, 2.0, 0.5, 10.0, 0.5, 0.6], [200.0, 20.0, 0.2, 60.0, 5.0, 0.3]][:max(1, n_starts)]
    kp = search(obj, box, st)
    K1, K2 = kernels(kp)
    b = lsq(_gl_design(r_fit, K1, K2, falls_only=falls_only)[idx], yy, lb=lb, ub=ub)
    return _gl_design(r, K1, K2, falls_only=falls_only) @ b, kp, b
