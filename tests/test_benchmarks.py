"""Sanity checks of the added benchmarks (pdv/gl.py variants, arch_models.py, heston_models.py, garch.py, har.py) on
simulated data. Runs in about a minute:

    python tests/test_benchmarks.py        (or: pytest tests)
"""
import os, sys
import numpy as np
from scipy.special import gamma
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pdv import arch_models as A, backtest, garch as G, gl, har, heston_models as H  # noqa: E402
from pdv.gl import causal_conv  # noqa: E402

L, T = 200, 3000
rng = np.random.default_rng(2)
r = 0.01 * rng.standard_t(4, T) / np.sqrt(2)              # fat-tailed daily returns
r[0] = 0.0
idx = np.arange(L - 1, 2500)


def r2(pred, truth, s=slice(L, None)):
    return 1 - np.var(pred[s] - truth[s]) / np.var(truth[s])


def test_mittag_leffler_cdf_matches_power_series():
    """F(t) = 1 - E_alpha(-lam t^alpha); E_alpha(-x) = sum_k (-x)^k / Gamma(alpha k + 1) for moderate x"""
    for a in (0.55, 0.75, 0.95):
        for lam in (0.5, 3.0):
            t = np.array([0.001, 0.01, 0.1, 0.5])
            x = lam * t ** a
            ser = np.array([sum((-xx) ** k / gamma(a * k + 1) for k in range(80)) for xx in x])
            assert np.max(np.abs((1 - ser) - H.mittag_leffler_cdf(t, a, lam))) < 1e-8
    K = H.ml_kernel(1000, 0.6, 2.0)
    assert np.all(K > 0) and K.sum() < 1


def test_variance_models_recover_planted_models():
    """noise-free data simulated from each variance model are fitted (almost) exactly, for both target types"""
    K1, K2 = gl.kernel(L, 1.2, 0.03), gl.kernel(L, 1.6, 0.05)
    R1, R2 = causal_conv(r, K1), causal_conv(r ** 2, K2)
    cases = [(A.fit_arch_tspl, 0.002 + 0.9 * R2),
             (A.fit_qarch, np.maximum(0.004 - 0.02 * R1 + 0.8 * R2, 1e-4)),
             (A.fit_zhawkes, 0.003 + 0.7 * R2 + 0.05 * R1 ** 2)]
    a = np.zeros(L); a[:30] = 2.0 * np.exp(-np.arange(30) / 8)
    cases.append((A.fit_arch, 0.002 + causal_conv(r ** 2, a)))
    Z = causal_conv(r, H.ml_kernel(L, 0.55, 2.0))
    cases.append((H.fit_quadratic_rough_heston, 0.3 * (Z / np.std(Z[idx]) - 1.0) ** 2 * 1e-3 + 0.002))
    for fit, s2 in cases:
        for space, y in (("vol", np.sqrt(s2)), ("var", s2)):
            pred = fit(r, y, idx, space, L)[0]
            assert r2(pred, s2) > 0.999, (fit.__name__, space, r2(pred, s2))


def test_gl_variants_recover_planted_models():
    K2 = gl.kernel(L, 1.6, 0.05)
    sig = 0.05 + 0.8 * np.sqrt(np.maximum(causal_conv(r ** 2, K2), 0))
    assert r2(gl.fit_gl_activity(r, sig, idx, L)[0], sig) > 0.999
    K1e, K2e = gl.exp2_kernel(L, 80, 8, 0.4), gl.exp2_kernel(L, 30, 2, 0.5)
    sig = 0.06 - 0.04 * causal_conv(r, K1e) + 0.7 * np.sqrt(np.maximum(causal_conv(r ** 2, K2e), 0))
    assert r2(gl.fit_gl4(r, sig, idx, L)[0], sig) > 0.999
    m = H.ewma_trend(r, 0.3)
    sig = 0.06 + 0.4 * np.maximum(1.0 * np.std(m[idx]) - m, 0)
    pred, th, _ = H.fit_ewma_heston(r, sig, idx, L)
    assert r2(pred, sig) > 0.999 and np.allclose(th, [0.3, 1.0], atol=1e-2), th


def _simulate_gjr(th, n, seed):
    w, a, g, b, nu = th
    e = np.random.default_rng(seed).standard_t(nu, n) * np.sqrt((nu - 2) / nu)
    x, s2 = np.zeros(n), w / (1 - a - g / 2 - b)
    for t in range(n):
        x[t] = np.sqrt(s2) * e[t]
        s2 = w + (a + g * (x[t] < 0)) * x[t] ** 2 + b * s2
    return np.r_[0.0, x / 100]


def test_gjr_maximum_likelihood_and_implied_variance():
    th = [0.02, 0.02, 0.12, 0.88, 6.0]
    rr = _simulate_gjr(th, 6000, 5)
    f = G.fit_garch(rr, len(rr), "gjr")
    assert np.allclose(f.th, th, atol=[0.02, 0.03, 0.06, 0.04, 2.5]), f.th
    assert np.allclose(f.avg_variance(1), 252 * f.var_next)
    # the closed-form n-day average equals iterating the expected variance forward
    w, a, g, b = f.th[:4]
    p, t = a + g / 2 + b, 4000
    e, path = f.s2[t], []
    for _ in range(21):
        path.append(e); e = w + p * e
    assert np.isclose(f.avg_variance(21)[t], 252 * np.mean(path) / 1e4)


def test_egarch_and_aparch_fit():
    rr = _simulate_gjr([0.02, 0.02, 0.12, 0.88, 6.0], 4000, 7)
    for kind in ("egarch", "aparch"):
        f = G.fit_garch(rr, len(rr), kind)
        assert np.all(np.isfinite(f.var_next)) and np.all(f.var_next > 0)
        assert np.all(np.isfinite(f.avg_variance(21)))
        assert G._persistence(kind, f.th) < 1


def test_no_look_ahead():
    """changing returns after day 2600 changes neither the fit (on days up to 2499) nor any value before day 2600"""
    r2_ = r.copy(); r2_[2600:] = rng.normal(0, 0.05, T - 2600)
    y = 0.15 + 2 * np.sqrt(causal_conv(r ** 2, gl.kernel(L, 1.5, 0.05)))
    fits = [lambda x: gl.fit_gl_activity(x, y, idx, L)[0], lambda x: gl.fit_gl4(x, y, idx, L)[0],
            lambda x: har.fit_lhar(x, y, idx, "vol")[0], lambda x: H.fit_ewma_heston(x, y, idx, L)[0],
            lambda x: G.fit_garch(x, 2500, "gjr").var_next, lambda x: G.fit_garch(x, 2500, "egarch").var_next]
    fits += [lambda x, f=f: f(x, y, idx, "vol", L)[0] for f in (A.fit_arch, A.fit_arch_tspl, A.fit_qarch, A.fit_zhawkes,
                                                                 H.fit_quadratic_rough_heston)]
    for fit in fits:
        a, b = fit(r), fit(r2_)
        assert np.allclose(a[:2600], b[:2600], equal_nan=True)


def test_lhar_design():
    X = har.lhar_design(r, "var")
    t = 100
    assert np.isclose(X[t, 2], 252 * np.mean(r[t - 4:t + 1] ** 2))
    assert np.isclose(X[t, 6], np.mean(np.minimum(r[t - 21:t + 1], 0)))
    assert np.isclose(har.lhar_design(r, "vol")[t, 3], np.sqrt(X[t, 3]))


def test_model_names_are_checked():
    backtest.check_models(["GL direct", "QARCH", "EGARCH"], "vix")
    try:
        backtest.check_models(["GL direct", "QARHC"], "vix")
    except ValueError:
        return
    raise AssertionError("a misspelt model name was not caught")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
