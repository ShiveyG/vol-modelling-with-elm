"""
pdv/model.py - THE CORE MODEL. Everything that defines or estimates the PDV model is in this file.

Tags like [E4] refer to the numbered equations in GUIDE.md. Read the guide and this file side by side.

    sigma_t = a + sum_{l=0}^{L-1} f(l) g(r_{t-l})                          rank 1       [E2]
    sigma_t = a + sum_l f_minus(l) g(r_{t-l}) 1[r_{t-l} < 0]
                + sum_l f_plus(l)  g(r_{t-l}) 1[r_{t-l} > 0]                split        [E6]

f (memory over lags) and g (response to one return) are one-hidden-layer RANDOM networks with probit
activations: the hidden units are drawn at random and frozen; only the output weights (alpha for f, beta for g)
and the intercept a are estimated, by ridge regressions.

Contents
  1. Neurons            frozen random hidden units of f and g                  [E3] [E4]
  2. features           the tensors X, X_minus, X_plus                         [E5] [E7]
  3. ridge              ridge regression on standardised columns               [E8]
  4. fit_rank1          relaxed ridge -> SVD start -> alternating ridge (ALS)  [E9]-[E12]
  5. fit_split          split memories with one shared g (ALS)                 [E13]
  6. importance_neurons two-stage importance sampling of the hidden units      [E14]-[E16]
"""
import numpy as np
from scipy.signal import fftconvolve
from scipy.special import ndtr as Phi          # standard normal CDF = the probit activation

FLOOR = 0.02                                    # positivity floor for vol forecasts (2% annualised)   [E18]


def pos(s):
    """smooth positive part: sqrt(s^2 + 0.02^2) (realised-vol forecasts only; the vol-index fit is left linear)  [E18]"""
    return np.sqrt(s * s + FLOOR ** 2)


# =====================================================================================================================
# 1. Neurons: the frozen random hidden layers                                                             [E3] [E4]
# =====================================================================================================================
class Neurons:
    """Hidden units of the two networks. Only these four arrays define them; nothing here is estimated.

    f-network (lags):     F_i(l) = Phi( w_i (u_l - m_i) ),  u_l = log(1 + l) / log(L)                     [E3]
    g-network (returns):  G_j(r) = Phi( v_j (z - c_j) ) - Phi( -v_j c_j ),  z = r / s_r                  [E4]
                          plus two linear units  G_{n_g+1} = z  and  G_{n_g+2} = |z|
    The shift by Phi(-v_j c_j) gives G_j(0) = 0, hence g(0) = 0: a zero return adds nothing.
    """

    def __init__(self, L, n_f, n_g, s_r, seed):
        self.L, self.n_f, self.n_g, self.s_r = L, n_f, n_g, s_r
        rng = np.random.default_rng(seed)
        # f units: centres m on the log-lag scale u in [0, 1], slopes w of both signs (decays, plateaus, humps)
        self.m = rng.uniform(-0.1, 1.0, n_f)
        self.w = rng.uniform(2.0, 15.0, n_f) * rng.choice([-1, 1], n_f)
        # g units: centres c across -4..4 standard deviations of returns, slopes v of both signs
        self.c = rng.uniform(-4.0, 4.0, n_g)
        self.v = rng.uniform(0.5, 3.0, n_g) * rng.choice([-1, 1], n_g)

    def F(self, lags):
        """f hidden activations, shape (len(lags), n_f)                                                    [E3]"""
        u = np.log1p(np.asarray(lags, float)) / np.log(self.L)
        return Phi(self.w * (u[:, None] - self.m))

    def G(self, r):
        """g hidden activations, shape (len(r), n_g + 2): n_g probit units, then z, then |z|                [E4]"""
        z = np.asarray(r, float)[:, None] / self.s_r
        H = Phi(self.v * (z - self.c)) - Phi(self.v * (0.0 - self.c))
        return np.hstack([H, z, np.abs(z)])

    def G_linear(self, r):
        """g linear activations, shape (len(r), 2): z and |z| only (no probit units)"""
        z = np.asarray(r, float)[:, None] / self.s_r
        H = Phi(self.v * (z - self.c)) - Phi(self.v * (0.0 - self.c))
        return np.hstack([H, z])


# =====================================================================================================================
# 2. Features                                                                                              [E5] [E7]
# =====================================================================================================================
def features(nb, r, split=True):
    """X[t, i, j] = sum_{l=0}^{L-1} F_i(l) G_j(r_{t-l})                                                     [E5]
    split=True returns (X_minus, X_plus): the same sum over falls only (r < 0) and over rallies only (r > 0)  [E7]
    (X_minus + X_plus = X, since G(0) = 0). Each slice is a causal convolution: row t uses returns up to day t only.
    Stored as float32 to save memory (T x n_f x (n_g + 2) per tensor)."""
    T = len(r)
    Fm, Gm = nb.F(np.arange(nb.L)), nb.G(r)                       # (L, n_f), (T, n_g + 2)
    masks = (r < 0, r > 0) if split else (np.ones(T, bool),)
    out = []
    for mask in masks:
        Gs = Gm * mask[:, None]
        X = np.empty((T, nb.n_f, Gm.shape[1]), np.float32)
        for i in range(nb.n_f):                                   # convolve every g column with lag kernel F_i
            X[:, i, :] = fftconvolve(Gs, Fm[:, i:i + 1], axes=0)[:T]
        out.append(X)
    return out if split else out[0]


def features_late(nb, r):
    """
    Late-combination features.

    Nonlinear branch:
        X_g[t, i, j] = sum_l F_i(l) G_j(r[t-l])

    Linear branch:
        X_z[t, i] = sum_l F_i(l) z[t-l]

    The two branches are fitted with independent temporal kernels.
    No |z| feature is included.
    """
    T = len(r)

    Fm = nb.F(np.arange(nb.L))
    z = np.asarray(r, float) / nb.s_r

    # Nonlinear probit response, with G(0) = 0.
    H = Phi(
        nb.v * (z[:, None] - nb.c)
    ) - Phi(-nb.v * nb.c)

    X_g = np.empty((T, nb.n_f, nb.n_g), dtype=np.float32)
    X_z = np.empty((T, nb.n_f, 1), dtype=np.float32)

    for i in range(nb.n_f):
        X_g[:, i, :] = fftconvolve(
            H, Fm[:, i:i + 1], axes=0
        )[:T]

        X_z[:, i, 0] = fftconvolve(
            z[:, None], Fm[:, i:i + 1], axes=0
        )[:T, 0]

    return X_g, X_z



def X_beta(X, beta):
    """sum_j X[t, i, j] beta_j -> (T, n_f): with g fixed, the model is linear in the f weights alpha"""
    return np.einsum("tij,j->ti", X, beta)


def X_alpha(X, alpha):
    """sum_i X[t, i, j] alpha_i -> (T, n_g + 2): with f fixed, the model is linear in the g weights beta"""
    return np.einsum("tij,i->tj", X, alpha)


# =====================================================================================================================
# 3. Ridge regression                                                                                          [E8]
# =====================================================================================================================
def ridge(D, y, lam):
    """min over (a, c) of  sum_t (y_t - a - D_t c)^2 + n sum_k lam_k (sd_k c_k)^2                              [E8]
    Columns are standardised (mean 0, sd 1) before penalising, so a penalty means the same whatever the units of a
    feature; the intercept a is not penalised. lam: one number for all columns or one per column.
    Returns (a, c) on the original scale of D."""
    mu, sd = D.mean(0), D.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)                           # a constant column gets coefficient ~0
    Z = (D - mu) / sd
    n, p = Z.shape
    pen = n * np.broadcast_to(np.asarray(lam, float), (p,))
    cz = np.linalg.solve(Z.T @ Z + np.diag(pen), Z.T @ (y - y.mean()))
    c = cz / sd
    return y.mean() - mu @ c, c


def g_penalties(n_g, lam, lam_z=None, lam_abs=None):
    """penalty for each g column: lam for the probit units; lam_z for the z unit, lam_abs for the |z| unit
    (None = same as lam). 10 removes a unit in practice (its coefficient is shrunk ~10x more than the rest)."""
    return np.r_[np.full(n_g, lam), lam if lam_z is None else lam_z, lam if lam_abs is None else lam_abs]


# =====================================================================================================================
# 4. Rank 1: relaxed ridge -> SVD start -> alternating ridge                                               [E9]-[E12]
# =====================================================================================================================
def fit_rank1(X, y, lam, lam_g, n_iter=200, tol=1e-10):
    """sigma_t = a + alpha' X_t beta, fitted on the rows of X, y given (already restricted to training days).
    lam: penalty on the f weights alpha; lam_g: penalties on the g weights beta (g_penalties).
    Returns (a, alpha, beta)."""
    T, nf, ng = X.shape
    # [E10] relaxed problem: replace alpha beta' by a free n_f x (n_g+2) matrix C -> linear -> one ridge.
    #       Column (i, j) of the flattened X gets the penalty of g column j.
    _, c = ridge(X.reshape(T, nf * ng), y, np.tile(lam_g, nf))
    C = c.reshape(nf, ng)
    # [E11] start from the best rank-1 approximation of C: C ~ s1 u1 v1'  ->  alpha = u1 sqrt(s1), beta = v1 sqrt(s1)
    U, S, Vt = np.linalg.svd(C)
    alpha, beta = U[:, 0] * np.sqrt(S[0]), Vt[0] * np.sqrt(S[0])
    # [E12] alternating ridge (ALS): each step is an exact ridge regression given the other factor. (Because columns are
    #       standardised, the penalty on alpha depends on beta and vice versa, so this is not descent on one fixed
    #       objective; we simply stop at the first step that no longer lowers the in-sample MSE, or after n_iter steps.)
    prev = np.inf
    for _ in range(n_iter):
        a, alpha = ridge(X_beta(X, beta), y, lam)                # alpha-step: g fixed, linear in alpha
        D = X_alpha(X, alpha)
        a, beta = ridge(D, y, lam_g)                             # beta-step: f fixed, linear in beta
        mse = np.mean((y - a - D @ beta) ** 2)
        if prev - mse < tol * prev:                              # stop when the fit no longer improves
            break
        prev = mse
    return a, alpha, beta


# =====================================================================================================================
# 5. Split: separate memories for falls and rallies, one g                                                     [E13]
# =====================================================================================================================
def fit_split(Xm, Xp, y, beta0, lam, lam_g, n_iter=200, tol=1e-10):
    """sigma_t = a + alpha_minus' Xm_t beta + alpha_plus' Xp_t beta, on training rows (already restricted).
    Started from g of the rank-1 fit (beta0). alpha-step: one ridge on [Xm beta, Xp beta] (2 n_f columns);
    beta-step: one ridge on Xm' alpha_minus + Xp' alpha_plus. Returns (a, alpha_minus, alpha_plus, beta)."""
    nf, beta = Xm.shape[1], beta0
    prev = np.inf
    for _ in range(n_iter):
        a, c = ridge(np.hstack([X_beta(Xm, beta), X_beta(Xp, beta)]), y, lam)
        am, ap = c[:nf], c[nf:]
        D = X_alpha(Xm, am) + X_alpha(Xp, ap)
        a, beta = ridge(D, y, lam_g)
        mse = np.mean((y - a - D @ beta) ** 2)
        if prev - mse < tol * prev:
            break
        prev = mse
    return a, am, ap, beta


def fit_late(X_g, X_z, y, lam, lam_g, lam_z,
             n_iter=200, tol=1e-10):
    """
    Late-combination model:

        sigma_t = a
                + alpha_g' X_g[t] beta_g
                + alpha_z' X_z[t] beta_z

    Each branch has its own rank-1 coefficient matrix.

    lam   : penalty on both temporal coefficient vectors
    lam_g : penalties on nonlinear response coefficients
    lam_z : penalty on the linear response coefficient
    """
    T, nf, ng = X_g.shape
    _, nf_z, nz = X_z.shape

    if nf != nf_z or nz != 1:
        raise ValueError("Incompatible feature dimensions.")

    # --------------------------------------------------
    # [1] Joint relaxed ridge initialisation
    # --------------------------------------------------
    X_joint = np.concatenate(
        [X_g.reshape(T, nf * ng),
         X_z.reshape(T, nf * nz)],
        axis=1,
    )

    penalties = np.r_[
        np.tile(np.asarray(lam_g), nf),
        np.full(nf * nz, lam_z),
    ]

    _, c = ridge(X_joint, y, penalties)

    C_g = c[:nf * ng].reshape(nf, ng)
    C_z = c[nf * ng:].reshape(nf, nz)

    # --------------------------------------------------
    # [2] Separate rank-1 SVD initialisations
    # --------------------------------------------------
    Ug, Sg, Vtg = np.linalg.svd(C_g, full_matrices=False)
    Uz, Sz, Vtz = np.linalg.svd(C_z, full_matrices=False)

    alpha_g = Ug[:, 0] * np.sqrt(Sg[0])
    beta_g = Vtg[0] * np.sqrt(Sg[0])

    alpha_z = Uz[:, 0] * np.sqrt(Sz[0])
    beta_z = Vtz[0] * np.sqrt(Sz[0])

    # --------------------------------------------------
    # [3] Alternating ridge updates
    # --------------------------------------------------
    prev = np.inf

    for _ in range(n_iter):

        # Update both temporal kernels jointly.
        D_g = X_beta(X_g, beta_g)
        D_z = X_beta(X_z, beta_z)

        D_alpha = np.hstack([D_g, D_z])

        _, alpha = ridge(
            D_alpha,
            y,
            np.full(2 * nf, lam),
        )

        alpha_g = alpha[:nf]
        alpha_z = alpha[nf:]

        # Update both response coefficient vectors jointly.
        D_g = X_alpha(X_g, alpha_g)
        D_z = X_alpha(X_z, alpha_z)

        D_beta = np.hstack([D_g, D_z])

        penalties = np.r_[
            np.asarray(lam_g),
            np.full(nz, lam_z),
        ]

        a, beta = ridge(D_beta, y, penalties)

        beta_g = beta[:ng]
        beta_z = beta[ng:]

        # Combined prediction and stopping criterion.
        mse = np.mean(
            (y - a - D_g @ beta_g - D_z @ beta_z) ** 2
        )

        if prev - mse < tol * prev:
            break

        prev = mse

    return a, alpha_g, beta_g, alpha_z, beta_z



def predict_rank1(X, a, alpha, beta):
    return a + np.einsum("tij,i,j->t", X, alpha, beta)


def predict_split(Xm, Xp, a, am, ap, beta):
    return a + np.einsum("tij,i,j->t", Xm, am, beta) + np.einsum("tij,i,j->t", Xp, ap, beta)


def predict_late(X_g, X_z, model):
    a, alpha_g, beta_g, alpha_z, beta_z = model

    return (
        a
        + np.einsum("tij,i,j->t", X_g, alpha_g, beta_g)
        + np.einsum("tij,i,j->t", X_z, alpha_z, beta_z)
    )



# =====================================================================================================================
# 6. Importance sampling of the hidden units                                                               [E14]-[E16]
# =====================================================================================================================
Z_RANGE = np.linspace(-4, 4, 161)               # returns (in sd) over which a g unit's swing is measured


def importance_neurons(r, targets, j, s_r, L=1000, n_s1=40, n_i=40, lam_s1=0.3, seeds_s1=3, n_sets=10, share_uniform=0.25,
                       seed_offset=0):
    """Stage 1 [E14]: seeds_s1 uniform n_s1+n_s1 rank-1 fits (plain ridge, penalty lam_s1) for every target in
             targets = [(y, idx), ...] (one per horizon, or the vol index).
    Importance [E15]: every hidden unit gets |output weight| x (max - min of its activation over the range of interest):
             a unit matters if the fit gave it weight AND it actually varies there. Units of all stage-1 fits are pooled.
    Stage 2 [E16]: n_sets sets of n_i+n_i units; in each, 75% are drawn from the pool with probability proportional to
             importance and jittered, 25% are fresh uniform draws (keeps exploring). j = index of the refit, so every
             refit and set has its own reproducible random numbers. seed_offset = k > 0 draws a completely different,
             equally valid set of random numbers (a repeat of the whole experiment); 0 reproduces the reference results.
             Returns a list of Neurons."""
    lg = np.arange(L)
    pool_g, pool_f, imp_g, imp_f = [], [], [], []
    for s in range(seeds_s1):
        nb = Neurons(L, n_s1, n_s1, s_r, seed=s + 1000 * seed_offset)
        X = features(nb, r, split=False)
        for y, idx in targets:
            _, alpha, beta = fit_rank1(X[idx], y[idx], lam_s1, np.full(n_s1 + 2, lam_s1))
            Hg = Phi(nb.v * (Z_RANGE[:, None] - nb.c))           # probit g units only (the 2 linear units are not sampled)
            imp_g += list(np.ptp(Hg, 0) * np.abs(beta[:n_s1])); pool_g += list(zip(nb.c, nb.v))
            imp_f += list(np.ptp(nb.F(lg), 0) * np.abs(alpha)); pool_f += list(zip(nb.m, nb.w))
        del X
    pool_g, pool_f = np.array(pool_g), np.array(pool_f)
    imp_g, imp_f = np.array(imp_g) / np.sum(imp_g), np.array(imp_f) / np.sum(imp_f)
    out = []
    for s in range(n_sets):
        nb = Neurons(L, n_i, n_i, s_r, seed=200 + s + 1000 * seed_offset)             # its first ku units serve as the uniform 25%
        rng = np.random.default_rng(10_000 * j + s + 1_000_000 * seed_offset)
        ku = int(round(share_uniform * n_i)); ki = n_i - ku
        jg, jf = rng.choice(len(pool_g), ki, p=imp_g), rng.choice(len(pool_f), ki, p=imp_f)
        nb.c = np.r_[pool_g[jg, 0] + rng.normal(0, 0.3, ki), nb.c[:ku]]               # centre jitter: 0.3 sd of returns
        nb.v = np.r_[pool_g[jg, 1] * np.exp(rng.normal(0, 0.2, ki)), nb.v[:ku]]       # slope jitter: x e^N(0, 0.2^2)
        nb.m = np.r_[pool_f[jf, 0] + rng.normal(0, 0.05, ki), nb.m[:ku]]
        nb.w = np.r_[pool_f[jf, 1] * np.exp(rng.normal(0, 0.2, ki)), nb.w[:ku]]
        out.append(nb)
    return out
