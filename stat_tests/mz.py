"""
Mincer-Zarnowitz regressions and forecast encompassing.

  MZ:            target = a + b * forecast + e
                 R2 = information content (unchanged by any linear recalibration of the forecast);
                 a = 0 and b = 1 for an unbiased forecast; b < 1: the forecast moves too much.
                 Realised vol: in variance, vol and log-vol space. Vol index: in points.
  Encompassing:  target = a + w1 * PDV + w2 * other + e
                 w1 significant: PDV carries information the other model does not; w2 likewise.
Standard errors: Newey-West with h lags (realised vol, overlapping targets) or 22 lags (vol index).

    python stat_tests/mz.py [results/.../forecasts.pkl ...]
Writes tests/mz.txt, tests/mz.csv (every regression), tests/mz_by_year.csv and tests/mz_by_year_<case>.png.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def degenerate(X):
    """True when a regressor (other than the intercept) is constant, or the columns are collinear: e.g. a forecast that
    stays at its floor for the whole period (Threshold EWMA Heston in a calm year). The regression is then undefined."""
    Z = X[:, 1:]
    sd = Z.std(0)
    if np.any(sd <= 1e-9 * np.maximum(1.0, np.abs(Z.mean(0)))):
        return True
    return np.linalg.matrix_rank((Z - Z.mean(0)) / sd) < Z.shape[1]


def ols_hac(y, X, lags):
    """OLS with Newey-West (Bartlett) covariance. Returns beta, covariance, R2 (all NaN when the regression is undefined)."""
    k = X.shape[1]
    if degenerate(X):
        return np.full(k, np.nan), np.full((k, k), np.nan), np.nan
    XtX_inv = np.linalg.inv(X.T @ X); beta = XtX_inv @ X.T @ y; e = y - X @ beta
    u = X * e[:, None]; S = u.T @ u
    for L in range(1, lags + 1):
        G = u[L:].T @ u[:-L]; S += (1 - L / (lags + 1)) * (G + G.T)
    return beta, XtX_inv @ S @ XtX_inv, 1 - e @ e / np.sum((y - y.mean()) ** 2)


def mz(y, f, lags):
    b, V, r2 = ols_hac(y, np.column_stack([np.ones_like(f), f]), lags)
    if not np.isfinite(r2):
        return dict(a=np.nan, b=np.nan, t_a0=np.nan, t_b1=np.nan, p_a0_b1=np.nan, R2=np.nan)
    d = b - np.array([0.0, 1.0]); W = float(d @ np.linalg.solve(V, d))
    return dict(a=b[0], b=b[1], t_a0=b[0] / np.sqrt(V[0, 0]), t_b1=(b[1] - 1) / np.sqrt(V[1, 1]), p_a0_b1=1 - stats.chi2.cdf(W, 2), R2=r2)


def run(pk):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, yrows, erows, lines = [], [], [], []
    for c in C.cases(pk):
        lags, models = max(c["lags"] - 5, 1) if c["kind"] == "rv" else c["lags"], list(c["F"])
        spaces = ({"variance": lambda v: v, "vol": np.sqrt, "log vol": lambda v: 0.5 * np.log(np.maximum(v, C.FL))}
                  if c["kind"] == "rv" else {"points": lambda v: v})
        S = C.subsets(c)
        for sname, s in S.items():
            for sp, tf in spaces.items():
                for m in models:
                    rows.append(dict(index=c["name"], h=c["h"], days=sname, space=sp, model=m, n=int(s.sum()), **mz(tf(c["y"][s]), tf(c["F"][m][s]), lags)))
        ok, vs = C.common_days(c), list(spaces.values())[min(1, len(spaces) - 1)]          # by year: vol space / points
        for Y in sorted(set(c["dates"].year[ok])):
            s = ok & (c["dates"].year == Y)
            if s.sum() >= 60:
                for m in models:
                    yrows.append(dict(index=c["name"], h=c["h"], year=Y, model=m, R2=mz(vs(c["y"][s]), vs(c["F"][m][s]), lags)["R2"]))
        p1 = C.main_pdv(c)
        for p2 in [m for m in models if m != p1] if p1 else []:
            for sname, s in S.items():
                X = np.column_stack([np.ones(s.sum()), vs(c["F"][p1][s]), vs(c["F"][p2][s])])
                b, V, r2 = ols_hac(vs(c["y"][s]), X, lags); se = np.sqrt(np.diag(V))
                erows.append(dict(index=c["name"], h=c["h"], days=sname, model_1=p1, model_2=p2, n=int(s.sum()), w1=b[1], t_w1=b[1] / se[1],
                                  w2=b[2], t_w2=b[2] / se[2], R2_both=r2))
        R = pd.DataFrame([r for r in rows if r["index"] == c["name"] and r["h"] == c["h"]])
        lines.append(f"\n=================== {c['label']} (Newey-West, {lags} lags) ===================")
        for sp in spaces:
            lines.append(f"\n-- R2 of target on forecast, {sp} space")
            lines.append(R[R.space == sp].pivot_table(index="days", columns="model", values="R2", sort=False).reindex(columns=models).round(3).to_string())
        sp0 = "vol" if c["kind"] == "rv" else "points"
        v = R[(R.space == sp0) & (R.days == "all days")].set_index("model").reindex(models)
        scale = 100 if c["kind"] == "rv" else 1
        lines.append(f"\n-- {sp0} space, all days: intercept a ({'vol pts' if c['kind'] == 'rv' else 'pts'}), slope b, joint p-value of a = 0, b = 1 (small = biased)")
        lines.append(pd.DataFrame({"a": v.a * scale, "b": v.b, "t(b = 1)": v.t_b1, "p(a = 0, b = 1)": v.p_a0_b1}).round(3).to_string())
        E = pd.DataFrame([r for r in erows if r["index"] == c["name"] and r["h"] == c["h"]])
        if not E.empty:
            lines.append(f"\n-- encompassing, {sp0} space: target = a + w1 {p1} + w2 model_2  (w [t])")
            E["cell"] = E.apply(lambda z: f"w1 {z.w1:+.2f} [{z.t_w1:+.1f}]  w2 {z.w2:+.2f} [{z.t_w2:+.1f}]", axis=1)
            lines.append(E.pivot_table(index="model_2", columns="days", values="cell", aggfunc="first", sort=False).to_string())
        Yr = pd.DataFrame([r for r in yrows if r["index"] == c["name"] and r["h"] == c["h"]])
        if not Yr.empty:
            fig, ax = plt.subplots(figsize=(10, 4))
            for m in models:
                q = Yr[Yr.model == m]; ax.plot(q.year, q.R2, "-o", ms=3, lw=1.3, label=m)
            ax.axhline(0, color="#999", lw=0.6); ax.grid(alpha=0.3); ax.legend(fontsize=7, frameon=False)
            ax.set_title(f"{c['label']}: R2 of target on forecast by year ({sp0} space)", loc="left", fontsize=10)
            fig.tight_layout(); fig.savefig(os.path.join(C.out_dir(pk), f"mz_by_year_{'vix' if c['h'] == 0 else 'h' + str(c['h'])}.png"), dpi=100); plt.close(fig)
    pd.DataFrame(yrows).to_csv(os.path.join(C.out_dir(pk), "mz_by_year.csv"), index=False)
    pd.DataFrame(erows).to_csv(os.path.join(C.out_dir(pk), "mz_encompassing.csv"), index=False)
    C.write(pk, "mz", "\n".join(lines), pd.DataFrame(rows))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    for pk in C.result_files(sys.argv[1:]):
        run(pk)
