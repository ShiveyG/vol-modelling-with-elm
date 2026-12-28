"""
pdv/heston_models.py - Heston-type benchmarks from the comparison in Guyon and Lekeufack (2023), written as
path-dependent models: the variance is a function of past returns only (the volatility's own noise is the price's,
as in the PDV setting), so they can be fitted and compared on the same days and targets as every other model.

  Quadratic rough Heston (Gatheral, Jusselin and Rosenbaum 2020)
      s2_t = a (Z_t - b)^2 + c,       a, c >= 0
      Z_t  = sum_l K(l) r_{t-l},      K(l) = F((l + 1) / 252) - F(l / 252)
      F    = CDF of the Mittag-Leffler distribution with parameters (alpha, lam):  F(t) = 1 - E_alpha(-lam t^alpha)
      i.e. Z is a moving average of past returns whose kernel is the Mittag-Leffler density
      f(t) = lam t^(alpha - 1) E_{alpha,alpha}(-lam t^alpha): rough near 0 (t^(alpha - 1), Hurst H = alpha - 1/2) and a
      power-law tail. A parabola in the trend Z: falls (Z < b) and large rallies both raise variance.
      Nonlinear parameters: alpha in [0.51, 0.99] (H in [0.01, 0.49]), lam (per year), b (searched in units of the
      standard deviation of Z on the training days; a then absorbs the scale of Z).

  Threshold EWMA Heston (Parent 2023, 'The EWMA Heston model', Quantitative Finance 23(1), the thresholded model of his
  Section 2.2 in the limit tau1, xi -> 0 of his Section 2.3, where the spot variance equals the attraction variance):
      sigma_t = nu + beta (mbar - m_t)_+                                    nu, beta >= 0
      m_t     = exp(-dt / tau2) m_{t-1} + r_t / tau2,   dt = 1/252          an exponentially weighted average of past
                                                                            returns, time scale tau2 (years)
      Below the threshold mbar (= alpha / beta in Parent's notation) volatility rises linearly as the trend falls; above
      it, the trend has no effect: falls raise volatility, rallies do not lower it below nu. This is the relation
      Parent fits to realised volatility in his Figure 2, and a VOLATILITY model, fitted like GL direct.
      Nonlinear parameters: tau2 (years) and mbar (searched in units of the standard deviation of m on the training
      days); nu and beta by sign-constrained linear least squares.

Estimation. Quadratic rough Heston, a variance model, as the ARCH-type models (kernel_fit.var_fit): least squares on
the volatility for a volatility target, ordinary least squares on the variance for a variance target; it returns the
fitted VARIANCE for every day of r. Threshold EWMA Heston, a volatility model, like GL direct; it returns the fitted
VOLATILITY. In both, coefficients by bounded linear least squares for given nonlinear parameters, Nelder-Mead over those.
"""
import numpy as np

from .gl import causal_conv
from .kernel_fit import Box, search, var_fit

# ---------------------------------------------------------------------------------------------------------------------
# Mittag-Leffler kernel
# ---------------------------------------------------------------------------------------------------------------------
def mittag_leffler_cdf(t, alpha, lam, M=24):
    """F(t) = 1 - E_alpha(-lam t^alpha) for t >= 0, 0 < alpha < 1: numerical inverse of its Laplace transform
    lam / (s (lam + s^alpha)) by the fixed Talbot method (Abate and Valko 2004) with M nodes (accurate to ~1e-9 here;
    checked against the power series in tests/test_benchmarks.py)"""
    t = np.atleast_1d(np.asarray(t, float))
    out = np.zeros_like(t)
    pos = t > 0
    tt = t[pos][:, None]
    th = np.arange(1, M) * np.pi / M
    cot = 1 / np.tan(th)
    rr = 2 * M / (5 * tt)
    s = rr * th * (cot + 1j)
    sig = th + (th * cot - 1) * cot

    def Fh(z):
        return lam / (z * (lam + z ** alpha))

    r0 = rr[:, 0]
    val = 0.5 * np.exp(r0 * tt[:, 0]) * Fh(r0 + 0j).real + np.sum((np.exp(tt * s) * Fh(s) * (1 + 1j * sig)).real, axis=1)
    out[pos] = r0 / M * val
    return out


def ml_kernel(L, alpha, lam):
    """K(l) = F((l + 1) / 252) - F(l / 252), l = 0 .. L-1: the Mittag-Leffler density averaged over each day"""
    F = mittag_leffler_cdf(np.arange(L + 1) / 252, alpha, lam)
    return np.diff(F)


QRH_BOX = Box([0.51, 0.01, -4.0], [0.99, 100.0, 4.0], [False, True, False])          # alpha, lam, b / sd(Z)


def fit_quadratic_rough_heston(r, y, idx, space, L=1000):
    """s2 = a (Z - b)^2 + c with a Mittag-Leffler moving average Z of past returns (Z scaled to unit sd on the training days).
    Returns (variance for every day of r, (alpha, lam, b / sd(Z)), (a, c))."""
    yy, r_fit = y[idx], r[: idx.max() + 1]
    lb, ub = [0.0, 0.0], [np.inf, np.inf]

    def design(th, x):                      # Z in units of its standard deviation on the training days, so that b is
        K = ml_kernel(L, th[0], th[1])      # searched on a well-scaled range (b / sd(Z) in [-4, 4])
        Z = causal_conv(x, K)
        Z = Z / np.std(causal_conv(r_fit, K)[idx])
        return np.column_stack([(Z - th[2]) ** 2, np.ones(len(x))])

    th = search(lambda th: var_fit(design(th, r_fit)[idx], yy, space, lb, ub)[1], QRH_BOX,
                [[0.51, 1.2, 1.0], [0.6, 5.0, 0.5], [0.8, 20.0, 1.5], [0.9, 1.0, 1.0]], maxiter=800)
    coef = var_fit(design(th, r_fit)[idx], yy, space, lb, ub)[0]
    return design(th, r) @ coef, th, coef


# ---------------------------------------------------------------------------------------------------------------------
# Threshold EWMA Heston
# ---------------------------------------------------------------------------------------------------------------------
EWMA_BOX = Box([0.02, -4.0], [2.0, 4.0], [True, False])           # tau2 (years), mbar / sd(m)


def ewma_trend(r, tau2):
    """m_t = exp(-dt / tau2) m_{t-1} + r_t / tau2 (dt = 1/252), started at 0: uses returns up to and including day t"""
    from scipy.signal import lfilter
    return lfilter([1.0 / tau2], [1.0, -np.exp(-1.0 / (252 * tau2))], np.asarray(r, float))


def fit_ewma_heston(r, y, idx, L=1000, n_starts=4):
    """threshold EWMA Heston: sigma = nu + beta (mbar - m)_+ with m an EWMA of past returns (volatility target y).
    Returns (sigma for every day of r, (tau2, mbar / sd(m)), (nu, beta))."""
    from .kernel_fit import lsq
    yy, r_fit = y[idx], r[: idx.max() + 1]
    lb, ub = [0.0, 0.0], [np.inf, np.inf]

    def design(th, x):
        m = ewma_trend(x, th[0])
        sd = np.std(ewma_trend(r_fit, th[0])[idx])
        return np.column_stack([np.ones(len(x)), np.maximum(th[1] * sd - m, 0.0)])

    def obj(th):
        D = design(th, r_fit)[idx]
        return np.mean((yy - D @ lsq(D, yy, None, lb, ub)) ** 2)

    st = [[0.276, 1.1], [0.15, 0.5], [0.6, 1.5], [0.05, 0.0]][:max(1, n_starts)]   # first: Parent's S&P estimate
    th = search(obj, EWMA_BOX, st)
    coef = lsq(design(th, r_fit)[idx], yy, None, lb, ub)
    return design(th, r) @ coef, th, coef
