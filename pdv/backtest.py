"""
pdv/backtest.py - the out-of-sample experiments. Expanding window: at the first trading day of every January the models are
re-estimated on all data before that day, then used (unchanged) for every day of that year. Nothing is chosen on test data.

  run_realised_vol(cfg)   forecast realised vol over the next h days (h = 1, 5, 21), all models fitted per horizon
  run_vol_index(cfg)      explain the vol index (VIX / 100) on day t from returns up to and including day t
  tune_vol_index(cfg)     optional, cfg["tune"] = "once": choose the PDV penalties (lam, lam_z, lam_abs) ONCE, on the years
                          just before the first test year; run_vol_index then uses them, unchanged, for every test year.
                          cfg["tune"] = "yearly": the same choice is redone inside every refit year, on the years just
                          before that test year (_tune_year). "off" (default): the penalties in cfg are used as they are.

Every refit year is an independent task (its own random numbers, seeded by the refit's index j), so the years run in
parallel and the results do not depend on the number of workers. Model code is in model.py (PDV), gl.py (GL and its
variants), arch_models.py, heston_models.py, garch.py and har.py (the other benchmarks); this file only arranges data,
calls the fits and collects forecasts. The benchmark list and how each is fitted in the two tasks: BENCHMARKS below.
"""
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from . import arch_models, data, garch, gl, har, heston_models, model as M
from .kernel_fit import VAR_FLOOR, var_fit

L = 1000                                  # memory window: lags 0 .. 999 trading days (~4 years)
ZP = np.linspace(-6, 6, 241)              # grid of z = r / s_r on which g is stored for the shape plots
_W = {}                                   # per-worker data (filled by _init)

# ---- benchmarks added from the comparison in Guyon and Lekeufack (2023) and the GARCH family ------------------------
# Every one is refitted on the same expanding window and training days as PDV and GL, in both tasks.
#   vol index:     fitted by least squares on the volatility (vol index / 100); variance models through their square root
#   realised vol:  volatility models fitted to sqrt(RV(t, h)) like GL; variance models fitted to RV(t, h) by least squares
VOL_BENCHMARKS = {                        # model -> fit(r, y, idx, L) returning (sigma for every day, ...): like GL
    "GL activity only": lambda r, y, idx: gl.fit_gl_activity(r, y, idx, L),            # GL's Linear(Sigma)
    "GL 4-factor": lambda r, y, idx: gl.fit_gl4(r, y, idx, L),                         # GL's 4-factor Markovian PDV
    "Threshold EWMA Heston": lambda r, y, idx: heston_models.fit_ewma_heston(r, y, idx, L),   # Parent (2023)
}
VAR_BENCHMARKS = {                        # model -> fit(r, y, idx, space, L) returning (variance for every day, ...)
    "ARCH(1000)": arch_models.fit_arch,
    "ARCH-TSPL": arch_models.fit_arch_tspl,
    "QARCH": arch_models.fit_qarch,
    "ZHawkes": arch_models.fit_zhawkes,
    "Quadratic rough Heston": heston_models.fit_quadratic_rough_heston,
}
BENCHMARKS = list(VOL_BENCHMARKS) + list(VAR_BENCHMARKS) + ["LHAR"] + list(garch.GARCH_MODELS)
PDV_MODELS = ["ELM split", "ELM rank 1", "ELM late combination"]
KNOWN = {"rv": PDV_MODELS + ["GL direct", "Fall only PDV-GL", "HAR", "log-HAR", "GJR recalibrated", "vol index"] + BENCHMARKS,
         "vix": PDV_MODELS[:3] + ["GL direct", "Fall only PDV-GL", "RV -> vol index"] + BENCHMARKS}


def _sqrt_var(s2):
    return np.sqrt(np.maximum(s2, VAR_FLOOR))


def _benchmarks_vix(models, r, v, idx, out, R0):
    """the added benchmarks for the vol-index task: {model: fitted vol index / 100 on the days `out`}"""
    F = {}
    for m, fit in VOL_BENCHMARKS.items():
        if m in models:
            F[m] = fit(r, v, idx)[0][out]
    for m, fit in VAR_BENCHMARKS.items():
        if m in models:
            F[m] = _sqrt_var(fit(r, v, idx, "vol", L)[0])[out]
    if "LHAR" in models:
        F["LHAR"] = har.fit_lhar(r, v, idx, "vol")[0][out]
    for m, kind in garch.GARCH_MODELS.items():                # GARCH-implied 21-day variance, recalibrated
        if m in models:
            D = np.column_stack([np.ones(len(r)), garch.fit_garch(r, R0, kind).avg_variance(garch.VOL_INDEX_DAYS)])
            b = var_fit(D[idx], v[idx], "vol", [-np.inf, 0.0], [np.inf, np.inf])[0]
            F[m] = _sqrt_var(D @ b)[out]
    return F


def _benchmarks_rv(models, r, RV, idx_by_h, HS, R0, put, put_var):
    """the added benchmarks for the realised-vol task; results go through put (vol forecast) or put_var (variance)"""
    for m, fit in VOL_BENCHMARKS.items():
        if m in models:
            for h in HS:
                put(m, h, M.pos(fit(r, np.sqrt(RV[h]), idx_by_h[h])[0]))
    for m, fit in VAR_BENCHMARKS.items():
        if m in models:
            for h in HS:
                put_var(m, h, fit(r, RV[h], idx_by_h[h], "var", L)[0])
    if "LHAR" in models:
        for h in HS:
            put_var("LHAR", h, np.nan_to_num(har.fit_lhar(r, RV[h], idx_by_h[h], "var")[0], nan=0.0))
    for m, kind in garch.GARCH_MODELS.items():                # GARCH-implied h-day variance, recalibrated per horizon
        if m in models:
            fit = garch.fit_garch(r, R0, kind)
            for h in HS:
                D = np.column_stack([np.ones(len(r)), fit.avg_variance(h)])
                b = var_fit(D[idx_by_h[h]], RV[h][idx_by_h[h]], "var", [-np.inf, 0.0], [np.inf, np.inf])[0]
                put_var(m, h, D @ b)


def check_models(models, kind):
    """stop early on a misspelt model name (it would otherwise give an empty forecast and no common test days)"""
    bad = [m for m in models if m not in KNOWN[kind]]
    if bad:
        raise ValueError(f"unknown model(s) {bad}; known for this task: {KNOWN[kind]}")


# =====================================================================================================================
# helpers
# =====================================================================================================================
def code_hash():
    """sha256 of the model code (pdv/*.py): stored with every result so a frozen run can be recognised"""
    import hashlib
    d = os.path.dirname(os.path.abspath(__file__))
    hsh = hashlib.sha256()
    for fn in sorted(f for f in os.listdir(d) if f.endswith(".py")):
        hsh.update(open(os.path.join(d, fn), "rb").read())
    return hsh.hexdigest()[:16]


def _init(cfg, kind):
    try:                                                  # one BLAS thread per worker: the years are the parallelism
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    _W.clear()
    _W.update(_prepare(cfg, kind))


def _prepare(cfg, kind):
    dates, r, vix = data.load(cfg["csv"])
    T = len(r)
    yrs = dates.astype("datetime64[Y]").astype(int) + 1970
    if kind == "rv":                                      # first test year = year of day L + MIN_YEARS + 1
        first_test = int(yrs[L - 1]) + cfg["min_years"] + 1
    else:
        first_test = cfg["first_test_year"]
        if first_test in (None, "", "auto"):
            first_test = data.vol_first_test_auto(dates, vix, L)
    refits = data.refit_days(dates, first_test)
    s_r = float(np.std(r[1:refits[0]]))                   # return scale: data before the first test year only   [E1]
    W = dict(cfg=cfg, dates=dates, r=r, vix=vix, T=T, yrs=yrs, refits=refits, s_r=s_r)
    if kind == "rv":
        W["RV"] = {h: data.realised_variance(r, h) for h in cfg["horizons"]}
    return W


def _run(cfg, kind, task):
    check_models(cfg["models"], kind)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    W = _prepare(cfg, kind)
    js = [j for j, R0 in enumerate(W["refits"]) if not cfg.get("only_years") or int(W["yrs"][R0]) in cfg["only_years"]]
    if not js:
        raise SystemExit(f"{cfg['name']}: none of ONLY_YEARS {cfg.get('only_years')} is a test year "
                         f"(test years: {int(W['yrs'][W['refits'][0]])}-{int(W['yrs'][W['refits'][-1]])})")
    workers = max(1, min(cfg.get("workers") or os.cpu_count() or 1, len(js)))
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
    print(f"{cfg['name']}: {len(js)} refit years from {int(W['yrs'][W['refits'][js[0]]])}, {workers} workers; models: {', '.join(cfg['models'])}",
          flush=True)
    t0, results = time.time(), []
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init, initargs=(cfg, kind)) as ex:
        futs = {ex.submit(task, j): j for j in js}
        for fu in as_completed(futs):
            results.append(fu.result())
            print(f"  refit {int(W['yrs'][W['refits'][futs[fu]]])} done ({time.time() - t0:.0f}s, {len(results)}/{len(js)})", flush=True)
    return W, results


# =====================================================================================================================
# realised vol
# =====================================================================================================================
def _rv_task(j):
    W, cfg = _W, _W["cfg"]
    r, RV, T, refits, s_r = W["r"], W["RV"], W["T"], W["refits"], W["s_r"]
    HS, models, S = sorted(cfg["horizons"]), cfg["models"], cfg["seeds"]
    R0 = refits[j]
    R1 = refits[j + 1] if j + 1 < len(refits) else T - 1
    out = np.arange(R0 - 1, R1 - 1)                          # forecast origins: closes from the last day before the refit
    # training rows for horizon h: targets fully observed before the refit day (t + h <= R0 - 1)        [E19]
    idx_by_h = {}
    for h in HS:
        ix = np.arange(L - 1, R0 - h)
        idx_by_h[h] = ix[np.isfinite(RV[h][ix]) & (RV[h][ix] > 0)]
    F, shapes = {}, []

    def put(m, h, sig):
        """vol forecast -> variance forecast with the training-window level; floor and cap as for every model   [E20]"""
        y, idx = RV[h], idx_by_h[h]
        var = np.maximum(sig ** 2 * np.mean(y[idx]) / np.mean(sig[idx] ** 2), 0.05 * np.mean(y[idx]))
        F[(m, h)] = np.minimum(var[out], 4.0 * np.nanmax(y[idx]))

    def put_var(m, h, var):
        """variance forecast: floor and cap as for HAR and GJR"""
        y, idx = RV[h], idx_by_h[h]
        F[(m, h)] = np.minimum(np.maximum(var[out], 0.05 * np.mean(y[idx])), 4.0 * np.nanmax(y[idx]))

    # ---- Guyon-Lekeufack, fitted directly to sqrt(RV(t, h))                                                 [E21]
    for m, fo in (("GL direct", False), ("Fall only PDV-GL", True)):
        if m in models:
            for h in HS:
                sig, _, _ = gl.fit_gl(r, np.sqrt(RV[h]), idx_by_h[h], fo, L)
                put(m, h, M.pos(sig))

    # ---- HAR and log-HAR (variance on r_t^2, weekly and monthly means of r^2)
    if "HAR" in models or "log-HAR" in models:
        cs = np.concatenate([[0.0], np.cumsum(r ** 2)])
        wk, mo, tt = np.full(T, np.nan), np.full(T, np.nan), np.arange(21, T)
        wk[tt], mo[tt] = 252 * (cs[tt + 1] - cs[tt - 4]) / 5, 252 * (cs[tt + 1] - cs[tt - 21]) / 22
        HX = np.column_stack([np.ones(T), 252 * r ** 2, wk, mo])
        fl = (1e-4) ** 2 * 252
        LX = np.column_stack([np.ones(T), np.log(np.maximum(HX[:, 1:], fl))])
        for h in HS:
            idx, y = idx_by_h[h], RV[h]
            ii = idx[(idx >= 22) & np.all(np.isfinite(HX[idx]), 1)]
            if "HAR" in models:
                b = np.linalg.lstsq(HX[ii], y[ii], rcond=None)[0]
                v = np.maximum(np.nan_to_num(HX[out] @ b, nan=np.mean(y[ii])), 0.05 * np.mean(y[ii]))
                F[("HAR", h)] = np.minimum(v, 4.0 * np.nanmax(y[idx]))
            if "log-HAR" in models:
                ly = np.log(np.maximum(y[ii], fl)); b = np.linalg.lstsq(LX[ii], ly, rcond=None)[0]
                v = np.maximum(np.exp(LX[out] @ b + 0.5 * np.var(ly - LX[ii] @ b)), 0.05 * np.mean(y[ii]))
                F[("log-HAR", h)] = np.minimum(v, 4.0 * np.nanmax(y[idx]))

    # ---- GJR-GARCH(1,1), Student-t QML on the window's daily returns, recalibrated to each horizon by OLS (garch.py)
    if "GJR recalibrated" in models:
        from . import garch
        s2 = garch.gjr_daily_variance(r, L, R0 - L)               # fitted on r[L .. R0-1]
        for h in HS:
            idx, y = idx_by_h[h], RV[h]
            ii = idx[idx >= L]
            b = np.linalg.lstsq(np.column_stack([np.ones(len(ii)), s2[ii]]), y[ii], rcond=None)[0]
            v = np.maximum(b[0] + b[1] * s2[out], 0.05 * np.mean(y[ii]))
            F[("GJR recalibrated", h)] = np.minimum(v, 4.0 * np.nanmax(y[idx]))

    # ---- the added benchmarks (Guyon-Lekeufack's comparison set, LHAR, GJR / EGARCH / APARCH)
    _benchmarks_rv(models, r, RV, idx_by_h, HS, R0, put, put_var)

    # ---- PDV on importance-sampled neurons                                                         [E14]-[E16]
    want_r1, want_sp, want_late = "ELM rank 1" in models, "ELM split" in models, "ELM late combination" in models
    if want_r1 or want_sp or want_late:
        lam = cfg["lam"]
        lam_g = M.g_penalties(cfg["n_i"], lam, cfg["lam_z"], cfg["lam_abs"])
        neurons = M.importance_neurons(r, [(np.sqrt(RV[h]), idx_by_h[h]) for h in HS], j, s_r, L, cfg["n_s1"], cfg["n_i"],
                                       cfg["lam_s1"], 3, S, 0.25, cfg.get("seed_offset", 0))
        acc = {(m, h): np.zeros(T) for m in models for h in HS}
        lg = np.arange(L)
        for si, nb in enumerate(neurons):
            Xm, Xp = M.features(nb, r)                                                                   # [E7]
            X = Xm + Xp
            # Late-combination features: nonlinear probit branch + linear z branch
            if want_late:
                Xg_late, Xz_late = M.features_late(nb, r)                                                                               # [E5]
            Fl, Gz = nb.F(lg), nb.G(ZP * s_r)
            lab = dict(year=int(W["yrs"][R0]), seed=si)
            for h in HS:
                y, idx = np.sqrt(RV[h]), idx_by_h[h]
                if want_r1 or want_sp:                                      # rank 1 is also the start of split
                    a, al, be = M.fit_rank1(X[idx], y[idx], lam, lam_g)                           # [E9]-[E12]
                    if want_r1:
                        acc[("ELM rank 1", h)] += M.pos(M.predict_rank1(X, a, al, be)) / S
                        if cfg["shapes"]:
                            shapes.append(dict(lab, h=h, model="ELM rank 1", a=float(a), f=(Fl @ al).astype(np.float32), g=(Gz @ be).astype(np.float32)))
                    if want_sp:
                        aj, am, ap, bj = M.fit_split(Xm[idx], Xp[idx], y[idx], be, lam, lam_g)           # [E13]
                        acc[("ELM split", h)] += M.pos(M.predict_split(Xm, Xp, aj, am, ap, bj)) / S
                        if cfg["shapes"]:
                            shapes.append(dict(lab, h=h, model="ELM split", a=float(aj), fm=(Fl @ am).astype(np.float32),
                                               fp=(Fl @ ap).astype(np.float32), g=(Gz @ bj).astype(np.float32)))
                # ---- ELM late combination
                if want_late:
                    lam_g_late = np.full(cfg["n_i"], lam)
                    lam_z_late = cfg["lam_z"]

                    late_model = M.fit_late(
                        Xg_late[idx],
                        Xz_late[idx],
                        y[idx],
                        lam=lam,
                        lam_g=lam_g_late,
                        lam_z=lam_z_late,
                    )

                    late_sig = M.predict_late(
                        Xg_late,
                        Xz_late,
                        late_model,
                    )

                    acc[("ELM late combination", h)] += (
                        M.pos(late_sig) / S
                    )
                    if cfg["shapes"]:
                        a_l, alpha_g, beta_g, alpha_z, beta_z = late_model

                        G_grid = nb.G(ZP * s_r)[:, :cfg["n_i"]]

                        shapes.append(dict(
                            lab,
                            h=h,
                            model="ELM late combination",
                            a=float(a_l),
                            fg=(Fl @ alpha_g).astype(np.float32),
                            gg=(G_grid @ beta_g).astype(np.float32),
                            fz=(Fl @ alpha_z).astype(np.float32),
                            beta_z=float(np.asarray(beta_z).ravel()[0]),
                        ))
            del Xm, Xp, X
        for m in ("ELM rank 1", "ELM split", "ELM late combination"):
            if m in models:
                for h in HS:
                    put(m, h, acc[(m, h)])                       # average of the seeds' sigma, then -> variance

    # ---- the vol index itself: RV(t, h) ~ c0 + c1 VIX_t^2 (optional)
    if "vol index" in models:
        vix = W["vix"]
        for h in HS:
            idx, y = idx_by_h[h], RV[h]; iv = idx[np.isfinite(vix[idx])]
            F[("vol index", h)] = np.full(len(out), np.nan)
            if len(iv) > 500:
                b = np.linalg.lstsq(np.column_stack([np.ones(len(iv)), (vix[iv] / 100) ** 2]), y[iv], rcond=None)[0]
                v = np.maximum(b[0] + b[1] * (vix[out] / 100) ** 2, 0.05 * np.mean(y[iv]))
                F[("vol index", h)] = np.minimum(v, 4.0 * np.nanmax(y[idx]))
    return j, out, F, shapes


def run_realised_vol(cfg):
    W, results = _run(cfg, "rv", _rv_task)
    T, HS = W["T"], sorted(cfg["horizons"])
    origins = np.arange(W["refits"][0] - 1, T - 1)
    Fall = {(m, h): np.full(T, np.nan) for m in cfg["models"] for h in HS}
    shapes = []
    for _, out, F, sh in results:
        for k, v in F.items():
            Fall[k][out] = v
        shapes += sh
    return dict(kind="rv", name=cfg["name"], dates=W["dates"][origins], origins=origins, vix=W["vix"][origins],
                RV={h: W["RV"][h][origins] for h in HS}, F={k: v[origins] for k, v in Fall.items()},
                shapes=shapes, ZP=ZP, s_r=W["s_r"], cfg=cfg, code_hash=code_hash())


# =====================================================================================================================
# vol index
# =====================================================================================================================
def _vix_task(j):
    W, cfg = _W, _W["cfg"]
    r, T, refits, s_r, models, S = W["r"], W["T"], W["refits"], W["s_r"], cfg["models"], cfg["seeds"]
    v = W["vix"] / 100                                                      # target in vol units           [E22]
    R0 = refits[j]
    R1 = refits[j + 1] if j + 1 < len(refits) else T
    out = np.arange(R0, R1)                                                 # explained days: that year
    idx = np.arange(L - 1, R0)
    idx = idx[np.isfinite(v[idx])]                                          # training days: all days before
    F, shapes, tu = {}, [], None
    want_r1, want_sp, want_late = "ELM rank 1" in models, "ELM split" in models, "ELM late combination" in models
    if want_r1 or want_sp or want_late:
        lam, lam_z, lam_abs = cfg["lam"], cfg["lam_z"], cfg["lam_abs"]
        if tune_mode(cfg) == "yearly":                                      # re-tune on the years just before this one
            tu = _tune_year(W, cfg, j)
            lam, lam_z, lam_abs = tu["chosen"]["lam"], tu["chosen"]["lam_z"], tu["chosen"]["lam_abs"]
        lam_g = M.g_penalties(cfg["n_i"], lam, lam_z, lam_abs)
        neurons = M.importance_neurons(r, [(v, idx)], j, s_r, L, cfg["n_s1"], cfg["n_i"], cfg["lam_s1"], 3, S, 0.25,
                                       cfg.get("seed_offset", 0))
        acc = {m: np.zeros(T) for m in ("ELM rank 1", "ELM split", "ELM late combination")}
        lg = np.arange(L)
        for si, nb in enumerate(neurons):
            Xm, Xp = M.features(nb, r)
            X = Xm + Xp
            Xg_late, Xz_late = (M.features_late(nb, r) if want_late else (None, None))
            Fl, Gz = nb.F(lg), nb.G(ZP * s_r)
            lab = dict(year=int(W["yrs"][R0]), seed=si, h=0)
            a, al, be = M.fit_rank1(X[idx], v[idx], lam, lam_g)
            acc["ELM rank 1"] += M.predict_rank1(X, a, al, be) / S             # no positivity transform here
            if cfg["shapes"] and want_r1:
                shapes.append(dict(lab, model="ELM rank 1", a=float(a), f=(Fl @ al).astype(np.float32), g=(Gz @ be).astype(np.float32)))
            if want_sp:
                aj, am, ap, bj = M.fit_split(Xm[idx], Xp[idx], v[idx], be, lam, lam_g)
                acc["ELM split"] += M.predict_split(Xm, Xp, aj, am, ap, bj) / S
                if cfg["shapes"]:
                    shapes.append(dict(lab, model="ELM split", a=float(aj), fm=(Fl @ am).astype(np.float32),
                                       fp=(Fl @ ap).astype(np.float32), g=(Gz @ bj).astype(np.float32)))
            if want_late:
                lam_g_late = np.full(cfg["n_i"], lam)
                lam_z_late = lam_z

                late_model = M.fit_late(
                    Xg_late[idx],
                    Xz_late[idx],
                    v[idx],
                    lam=lam,
                    lam_g=lam_g_late,
                    lam_z=lam_z_late,
                )

                acc["ELM late combination"] += (
                    M.predict_late(
                        Xg_late,
                        Xz_late,
                        late_model,
                    ) / S
                )
                if cfg["shapes"]:
                    a_l, alpha_g, beta_g, alpha_z, beta_z = late_model

                    G_grid = nb.G(ZP * s_r)[:, :cfg["n_i"]]

                    shapes.append(dict(
                        lab,
                        model="ELM late combination",
                        a=float(a_l),
                        fg=(Fl @ alpha_g).astype(np.float32),
                        gg=(G_grid @ beta_g).astype(np.float32),
                        fz=(Fl @ alpha_z).astype(np.float32),
                        beta_z=float(np.asarray(beta_z).ravel()[0]),
                    ))
            del Xm, Xp, X
        for m in ("ELM rank 1", "ELM split", "ELM late combination"):
            if m in models:
                F[m] = acc[m][out]
    for m, fo in (("GL direct", False), ("Fall only PDV-GL", True)):
        if m in models:
            F[m] = gl.fit_gl(r, v, idx, fo, L)[0][out]
    if "RV -> vol index" in models:                                         # OLS on trailing 5 / 22 / 66-day vol
        RX = np.column_stack([np.ones(T), data.trailing_vol(r, 5), data.trailing_vol(r, 22), data.trailing_vol(r, 66)])
        ii = idx[np.all(np.isfinite(RX[idx]), 1)]
        F["RV -> vol index"] = (RX @ np.linalg.lstsq(RX[ii], v[ii], rcond=None)[0])[out]
    F.update(_benchmarks_vix(models, r, v, idx, out, R0))                    # the added benchmarks
    return j, out, F, shapes, tu                                            # tu: this year's tuning ('yearly'), else None


# =====================================================================================================================
# vol index: tuning the PDV penalties (lam, lam_z, lam_abs)      cfg["tune"] = "off" | "once" | "yearly"
# =====================================================================================================================
#
# A validation year is explained by ELM split fitted on all days before it (the same expanding-window protocol as the
# backtest itself). For every setting in cfg["tune_grid"] (dicts with lam, lam_z, lam_abs) the model is fitted (rank 1 first,
# as its start) on tune_seeds importance-sampled neuron sets drawn on the days before the validation year, the seeds'
# forecasts are averaged and the squared errors on the validation year are summed. Over tune_val_years validation years,
# the setting with the lowest validation MSE wins, except that the default (cfg lam, lam_z, lam_abs) is kept unless the
# winner's MSE is more than tune_tol (e.g. 2%) lower: near-ties do not move the model away from the default.
#
#   once    the validation years are the tune_val_years years just before the FIRST test year; the chosen setting is
#           used, unchanged, for every test year (tune_vol_index)
#   yearly  the same choice is redone inside every refit year, on the tune_val_years years just before THAT test year;
#           the setting may differ from year to year (_tune_year, called from _vix_task)
#
# In both modes no test day is ever used: every validation year lies before the test year it serves. GL and the
# RV regression are not tuned.

def tune_mode(cfg):
    """'off', 'once' or 'yearly' from cfg['tune'] (True / '1' / 'once' = once; False / None / '0' / 'off' = off)"""
    t = cfg.get("tune", "off")
    if t is True:
        return "once"
    if t is None or t is False:
        return "off"
    t = str(t).strip().lower()
    if t in ("1", "true", "yes", "on", "once"):
        return "once"
    if t in ("0", "false", "no", "off", ""):
        return "off"
    if t in ("yearly", "year", "every year"):
        return "yearly"
    raise ValueError(f"tune = {cfg.get('tune')!r}: use 'off', 'once' or 'yearly'")


def _tune_grid(cfg):
    """the candidate settings as floats, with the default (cfg lam, lam_z, lam_abs) always among them; and the default"""
    default = dict(lam=cfg["lam"], lam_z=cfg["lam_z"], lam_abs=cfg["lam_abs"])
    grid = [dict(lam=float(g["lam"]), lam_z=float(g["lam_z"]), lam_abs=float(g["lam_abs"])) for g in cfg["tune_grid"]]
    if _key(default) not in [_key(g) for g in grid]:
        grid = [dict(default)] + grid
    return grid, default


def _key(g):
    return (g["lam"], g["lam_z"], g["lam_abs"])


def _tune_folds(W, cfg, first=None):
    """[(year, first day, end)] of the tune_val_years validation years just before the test day `first` (default: the
    first test day); end = first day of the next year (the test day `first` for the last validation year)"""
    yrs = W["yrs"]
    first = W["refits"][0] if first is None else first
    Y1, V = int(yrs[first]), int(cfg.get("tune_val_years", 3))
    folds = []
    for Y in range(Y1 - V, Y1):
        start = int(np.argmax(yrs >= Y))
        end = int(np.argmax(yrs >= Y + 1)) if Y + 1 < Y1 else first
        folds.append((Y, start, end))
    return folds


def _fold_sse(W, cfg, fold, jseed):
    """one validation year: fit ELM split for every grid setting on all days before it; return
    (year, summed squared errors per setting in vol-index points (None if skipped), training days, validation days)"""
    r, s_r = W["r"], W["s_r"]
    v = W["vix"] / 100
    Y, R0, R1 = fold
    idx = np.arange(L - 1, R0)
    idx = idx[np.isfinite(v[idx])]                                         # inner training: every day before the year
    iv = np.arange(R0, R1)
    iv = iv[np.isfinite(v[iv])]                                            # validation: the year itself
    grid, S = cfg["tune_grid"], cfg["tune_seeds"]
    if len(idx) < 252 * cfg["tune_min_years"] or len(iv) < 100:            # too little data before or in this year: skip
        return Y, None, len(idx), len(iv)
    neurons = M.importance_neurons(r, [(v, idx)], jseed, s_r, L, cfg["n_s1"], cfg["n_i"], cfg["lam_s1"], 3, S, 0.25,
                                   cfg.get("seed_offset", 0))              # neurons chosen on the inner training days only
    pred = np.zeros((len(grid), len(iv)))
    for nb in neurons:
        Xm, Xp = M.features(nb, r)                                         # features do not depend on the penalties:
        X = Xm + Xp                                                        # built once per neuron set, reused for the grid
        for gi, th in enumerate(grid):
            lam_g = M.g_penalties(cfg["n_i"], th["lam"], th["lam_z"], th["lam_abs"])
            _, _, be = M.fit_rank1(X[idx], v[idx], th["lam"], lam_g)
            aj, am, ap, bj = M.fit_split(Xm[idx], Xp[idx], v[idx], be, th["lam"], lam_g)
            pred[gi] += M.predict_split(Xm[iv], Xp[iv], aj, am, ap, bj) / S
        del Xm, Xp, X
    sse = np.sum((100 * (pred - v[iv])) ** 2, axis=1)                      # squared errors in vol-index points
    return Y, sse, len(idx), len(iv)


def _choose(results, grid, default, tol):
    """results: [(year, sse or None, training days, validation days)] in year order -> dict with the validation RMSE of every
    setting (overall and per validation year) and the chosen setting (the default unless the best is > tol better in MSE)"""
    used = [x for x in results if x[1] is not None]
    info = dict(grid=grid, default=default, tol=tol, val_years=[x[0] for x in used],
                skipped_years=[x[0] for x in results if x[1] is None], n_train=[x[2] for x in used], n_val=[x[3] for x in used])
    if not used:                                                           # nothing to tune on: keep the default
        return dict(info, chosen=dict(default), rmse=None, fold_rmse=None, best=None, kept_default=True)
    mse = np.sum([x[1] for x in used], 0) / np.sum([x[3] for x in used])
    fold_rmse = np.array([np.sqrt(x[1] / x[3]) for x in used]).T           # (settings, validation years)
    best = int(np.argmin(mse))
    d = [_key(g) for g in grid].index(_key(default))
    kept = bool(mse[d] <= mse[best] * (1 + tol))
    return dict(info, chosen=dict(grid[d] if kept else grid[best]), rmse=np.sqrt(mse), fold_rmse=fold_rmse, best=best,
                kept_default=kept)


def _tune_task(k):
    """'once': validation year k before the first test year (one task per validation year, run in parallel)"""
    W, cfg = _W, _W["cfg"]
    return (k,) + _fold_sse(W, cfg, _tune_folds(W, cfg)[k], 900 + k)


def tune_vol_index(cfg):
    """'once': choose (lam, lam_z, lam_abs) for the PDV models on the years before the first test year (see above).
    Returns a dict with the grid, the validation RMSE of every setting (overall and per year) and the chosen setting."""
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    grid, default = _tune_grid(cfg)
    cfg = dict(cfg, tune_grid=grid)
    W = _prepare(cfg, "vix")
    folds = _tune_folds(W, cfg)
    workers = max(1, min(cfg.get("workers") or os.cpu_count() or 1, len(folds)))
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
    print(f"{cfg['name']}: tuning {len(grid)} settings on validation years {folds[0][0]}-{folds[-1][0]} "
          f"({cfg['tune_seeds']} neuron sets per fit, {workers} workers)", flush=True)
    t0, results = time.time(), []
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init, initargs=(cfg, "vix")) as ex:
        futs = {ex.submit(_tune_task, k): k for k in range(len(folds))}
        for fu in as_completed(futs):
            results.append(fu.result())
            k, Y, sse = results[-1][:3]
            print(f"  validation year {Y} {'done' if sse is not None else 'skipped (too little data)'} ({time.time() - t0:.0f}s)",
                  flush=True)
    results.sort(key=lambda x: x[0])
    tu = dict(_choose([x[1:] for x in results], grid, default, cfg["tune_tol"]), mode="once")
    ch = tu["chosen"]
    if tu["rmse"] is None:
        print(f"{cfg['name']}: no usable validation year, keeping the default penalties", flush=True)
    else:
        d = [_key(g) for g in grid].index(_key(default))
        c = [_key(g) for g in grid].index(_key(ch))
        print(f"{cfg['name']}: chosen lam {ch['lam']}, lam_z {ch['lam_z']}, lam_abs {ch['lam_abs']} (validation RMSE "
              f"{tu['rmse'][c]:.3f}; default {tu['rmse'][d]:.3f}, best {tu['rmse'][tu['best']]:.3f})", flush=True)
    return tu


def _tune_year(W, cfg, j):
    """'yearly': choose the penalties for refit j on the tune_val_years years just before its test year (runs inside the
    refit's own task, so the refit years stay independent and parallel). The neuron sets get their own random numbers
    (seed index 1000 + 100 j + k), different from the refits' and from 'once'."""
    R0 = W["refits"][j]
    folds = _tune_folds(W, cfg, R0)
    res = [_fold_sse(W, cfg, fold, 1000 + 100 * j + k) for k, fold in enumerate(folds)]
    grid, default = _tune_grid(cfg)
    return dict(_choose(res, grid, default, cfg["tune_tol"]), year=int(W["yrs"][R0]))


def run_vol_index(cfg):
    mode, tuning = tune_mode(cfg), None
    if mode == "once":                                                     # choose the penalties once, before any test year
        tuning = tune_vol_index(cfg)
        cfg = dict(cfg, **tuning["chosen"])
    elif mode == "yearly":                                                 # choose them again inside every refit year
        grid, default = _tune_grid(cfg)
        cfg = dict(cfg, tune_grid=grid)
        print(f"{cfg['name']}: penalties re-tuned in every refit year on the {cfg['tune_val_years']} years before it "
              f"({len(grid)} settings, {cfg['tune_seeds']} neuron sets per fit)", flush=True)
    W, results = _run(cfg, "vix", _vix_task)
    T = W["T"]
    test = np.arange(W["refits"][0], T)
    Fall = {m: np.full(T, np.nan) for m in cfg["models"]}
    shapes, per_year = [], []
    for _, out, F, sh, tu in results:
        for k, v in F.items():
            Fall[k][out] = v
        shapes += sh
        if tu is not None:
            per_year.append(tu)
    if mode == "yearly":
        per_year.sort(key=lambda t: t["year"])
        tuning = dict(mode="yearly", grid=cfg["tune_grid"], default=_tune_grid(cfg)[1], tol=cfg["tune_tol"], years=per_year)
        for t in per_year:
            ch = t["chosen"]
            print(f"  {t['year']}: lam {ch['lam']}, lam_z {ch['lam_z']}, lam_abs {ch['lam_abs']}"
                  f"{'  (default)' if t['kept_default'] else ''}", flush=True)
    return dict(kind="vix", name=cfg["name"], dates=W["dates"][test], v=W["vix"][test] / 100, F={m: v[test] for m, v in Fall.items()},
                shapes=shapes, ZP=ZP, s_r=W["s_r"], cfg=cfg, tuning=tuning, code_hash=code_hash())
