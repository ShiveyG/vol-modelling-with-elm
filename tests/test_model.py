"""Sanity checks of the core model (pdv/model.py) on simulated data. Runs in about a minute:

    python tests/test_model.py        (or: pytest tests)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pdv import model as M  # noqa: E402

L, T = 200, 3000
rng = np.random.default_rng(1)
r = 0.01 * rng.standard_t(4, T) / np.sqrt(2)              # fat-tailed daily returns
s_r = float(np.std(r))


def test_g_zero_at_zero():
    """[E4] every g unit is 0 at a zero return, so g(0) = 0 whatever the weights"""
    nb = M.Neurons(L, 10, 10, s_r, seed=0)
    assert np.allclose(nb.G(np.array([0.0])), 0.0)


def test_features_causal_and_split():
    """[E5] X_t uses returns up to t only; [E7] X_minus + X_plus = X"""
    nb = M.Neurons(L, 8, 8, s_r, seed=0)
    Xm, Xp = M.features(nb, r)
    X = M.features(nb, r, split=False)
    assert np.allclose(Xm + Xp, X, atol=1e-5)
    r2 = r.copy(); r2[2000:] = rng.normal(0, 0.05, T - 2000)   # change the future
    X2 = M.features(nb, r2, split=False)
    assert np.allclose(X[:2000], X2[:2000], atol=1e-5)
    # direct sum for one day, unit (i, j)
    t, i, j = 1500, 3, 5
    direct = sum(nb.F(np.array([l]))[0, i] * nb.G(np.array([r[t - l]]))[0, j] for l in range(L))
    assert abs(direct - X[t, i, j]) < 1e-4 * max(1, abs(direct))


def test_ridge_closed_form():
    """[E8] ridge = the closed form on standardised columns, with one penalty per column"""
    D = rng.normal(size=(500, 4)) * [1, 10, 0.1, 3] + 5
    y = D @ [1, -0.2, 3, 0.5] + rng.normal(size=500)
    lam = np.array([0.0, 0.1, 1.0, 0.0])
    a, c = M.ridge(D, y, lam)
    mu, sd = D.mean(0), D.std(0); Z = (D - mu) / sd
    cz = np.linalg.solve(Z.T @ Z + 500 * np.diag(lam), Z.T @ (y - y.mean()))
    assert np.allclose(c, cz / sd) and np.isclose(a, y.mean() - mu @ (cz / sd))
    a0, c0 = M.ridge(D, y, 0.0)                              # no penalty = ordinary least squares
    b = np.linalg.lstsq(np.column_stack([np.ones(500), D]), y, rcond=None)[0]
    assert np.allclose(np.r_[a0, c0], b, atol=1e-8)


def _planted(nb, X_parts, al_list, be):
    sig = 0.15 + sum(np.einsum("tij,i,j->t", Xs, al, be) for Xs, al in zip(X_parts, al_list))
    return sig + 0.002 * rng.normal(size=T)


def test_rank1_recovers_planted_model():
    """[E9]-[E12] data simulated from a rank-1 model are fitted almost exactly"""
    nb = M.Neurons(L, 10, 10, s_r, seed=3)
    X = M.features(nb, r, split=False)
    al, be = rng.normal(0, 1, 10) / 10, np.r_[rng.normal(0, 1, 10) / 10, 0.0, 0.0]
    y = _planted(nb, [X], [al], be)
    idx = np.arange(L, T)
    a, al_h, be_h = M.fit_rank1(X[idx], y[idx], 1e-6, np.full(12, 1e-6))
    fit = M.predict_rank1(X, a, al_h, be_h)
    assert np.corrcoef(fit[idx], y[idx])[0, 1] > 0.98


def test_split_beats_rank1_when_memories_differ():
    """[E13] with different memories for falls and rallies, split fits clearly better than rank 1"""
    nb = M.Neurons(L, 10, 10, s_r, seed=4)
    Xm, Xp = M.features(nb, r)
    X = Xm + Xp
    be = np.r_[rng.normal(0, 1, 10) / 10, 0.0, 0.0]
    am = rng.normal(0, 1, 10) / 10; ap = rng.normal(0, 1, 10) / 10             # different memory shapes for falls and rallies
    y = _planted(nb, [Xm, Xp], [am, ap], be)
    idx = np.arange(L, T)
    lam_g = np.full(12, 1e-6)
    a, al, b1 = M.fit_rank1(X[idx], y[idx], 1e-6, lam_g)
    e1 = np.mean((y[idx] - M.predict_rank1(X, a, al, b1)[idx]) ** 2)
    a, am_h, ap_h, bj = M.fit_split(Xm[idx], Xp[idx], y[idx], b1, 1e-6, lam_g)
    e2 = np.mean((y[idx] - M.predict_split(Xm, Xp, a, am_h, ap_h, bj)[idx]) ** 2)
    assert e2 < 0.5 * e1


def test_importance_sampling_shapes():
    """[E14]-[E16] stage 2 returns n_sets neuron sets of the requested size, 25% of them uniform"""
    y = 0.15 + np.abs(r) * 5
    sets = M.importance_neurons(r, [(y, np.arange(L, T))], j=0, s_r=s_r, L=L, n_s1=8, n_i=8, lam_s1=0.3, seeds_s1=2, n_sets=3)
    assert len(sets) == 3 and all(len(nb.c) == 8 and len(nb.m) == 8 for nb in sets)
    assert np.allclose(sets[0].c[6:], M.Neurons(L, 8, 8, s_r, seed=200).c[:2])    # the uniform part


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok  {name}")
