"""
pdv/arch_models.py - quadratic ARCH / Hawkes benchmarks from the comparison in Guyon and Lekeufack (2023).
Each model makes the VARIANCE a function of past returns:

  ARCH(1000)   s2_t = c + sum_{l=0}^{999} a_l r_{t-l}^2                      a_l >= 0, c >= 0 (free lag weights)
  ARCH-TSPL    s2_t = c + b2 R2_t                                            b2 >= 0
  QARCH        s2_t = c + b1 R1_t + b2 R2_t                                  b1 <= 0, b2 >= 0
               (diagonal QARCH, Chicheportiche and Bouchaud 2014: a linear leverage term plus squared returns)
  ZHawkes      s2_t = c + b2 R2_t + bz R1_t^2                                b2, bz >= 0
               (Blanc, Donier and Bouchaud 2017: self-excitation by squared returns plus the Zumbach term, the
                square of a weighted trend; rallies and falls of the same size raise variance by the same amount)

  R1_t = sum_l K1(l) r_{t-l},  R2_t = sum_l K2(l) r_{t-l}^2  with GL's time-shifted power-law kernels (gl.kernel), so
  QARCH and ZHawkes differ from GL direct only in how R1 and R2 are combined. Lags 0 .. L-1 (L = 1000) as for GL.

Estimation (kernel_fit.var_fit): for a volatility target (vol index / 100) least squares on the volatility, solved as
reweighted least squares on the variance (the models stay linear in their coefficients); for a variance target
(realised variance) ordinary least squares. ARCH(1000): non-negative least squares on the 1000 lag weights. ARCH-TSPL,
QARCH, ZHawkes: bounded linear least squares for the coefficients, Nelder-Mead over the kernel parameters, which
minimises the volatility MSE (or the variance MSE for a variance target), as for GL direct.

Every fit returns the fitted VARIANCE for every day of r (and the parameters); the caller turns it into a volatility
(vol index) or uses it as the variance forecast (realised vol).
"""
import numpy as np
from scipy.optimize import nnls

from .gl import BOUNDS, causal_conv, kernel, starts
from .kernel_fit import VAR_FLOOR, Box, lag_matrix, search, var_fit

KERNEL_BOX = Box(BOUNDS[:, 0], BOUNDS[:, 1], [False, True, False, True])        # alpha1, delta1, alpha2, delta2


def fit_arch(r, y, idx, space, L=1000, irls=2):
    """ARCH(L) with free non-negative lag weights. Returns (variance for every day of r, (c, a))."""
    yy = y[idx]
    D = np.column_stack([np.ones(len(idx)), lag_matrix(r ** 2, idx, L)])
    sc = np.sqrt(np.mean(D ** 2, 0)) + 1e-30                                     # column scaling for conditioning

    def nn(t, w):                                                                # weighted NNLS, rows reduced by QR
        Q, R = np.linalg.qr(D * (w[:, None] if w is not None else 1.0) / sc)
        return nnls(R, Q.T @ (t * w if w is not None else t), maxiter=50 * D.shape[1])[0] / sc

    if space == "var":
        coef = nn(yy, None)
    else:
        coef = nn(yy ** 2, 1.0 / (2.0 * np.maximum(yy, 1e-4)))
        for _ in range(irls):
            coef = nn(yy ** 2, 1.0 / (np.sqrt(np.maximum(D @ coef, VAR_FLOOR)) + yy))
    c, a = coef[0], coef[1:]
    return c + causal_conv(r ** 2, a), (c, a)


def _tspl_fit(r, y, idx, space, design, lb, ub, kp_index, n_starts):
    """shared search for the kernel-based variance models: design(kp, r) -> columns; kp_index picks the kernel
    parameters the model uses (both kernels, or the activity kernel only)"""
    yy, r_fit = y[idx], r[: idx.max() + 1]
    box = Box(KERNEL_BOX.lo[kp_index], KERNEL_BOX.hi[kp_index], KERNEL_BOX.log[kp_index])
    kp = search(lambda kp: var_fit(design(kp, r_fit)[idx], yy, space, lb, ub)[1], box,
                [np.asarray(s)[kp_index] for s in starts(n_starts)])
    b = var_fit(design(kp, r_fit)[idx], yy, space, lb, ub)[0]
    return design(kp, r) @ b, kp, b


def fit_arch_tspl(r, y, idx, space, L=1000, n_starts=4):
    """ARCH-TSPL: s2 = c + b2 R2 (power-law kernel). Returns (variance, kernel params (alpha2, delta2), (c, b2))."""
    def design(kp, x):
        return np.column_stack([np.ones(len(x)), causal_conv(x ** 2, kernel(L, kp[0], kp[1]))])
    return _tspl_fit(r, y, idx, space, design, [-np.inf, 0.0], [np.inf, np.inf], [2, 3], n_starts)


def fit_qarch(r, y, idx, space, L=1000, n_starts=4):
    """diagonal QARCH: s2 = c + b1 R1 + b2 R2. Returns (variance, kernel params, (c, b1, b2))."""
    def design(kp, x):
        return np.column_stack([np.ones(len(x)), causal_conv(x, kernel(L, kp[0], kp[1])),
                                causal_conv(x ** 2, kernel(L, kp[2], kp[3]))])
    return _tspl_fit(r, y, idx, space, design, [-np.inf, -np.inf, 0.0], [np.inf, 0.0, np.inf], [0, 1, 2, 3], n_starts)


def fit_zhawkes(r, y, idx, space, L=1000, n_starts=4):
    """ZHawkes: s2 = c + b2 R2 + bz R1^2. Returns (variance, kernel params, (c, b2, bz))."""
    def design(kp, x):
        return np.column_stack([np.ones(len(x)), causal_conv(x ** 2, kernel(L, kp[2], kp[3])),
                                causal_conv(x, kernel(L, kp[0], kp[1])) ** 2])
    return _tspl_fit(r, y, idx, space, design, [-np.inf, 0.0, 0.0], [np.inf, np.inf, np.inf], [0, 1, 2, 3], n_starts)
