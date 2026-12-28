"""
Hansen (2005) test of Superior Predictive Ability. Each model in turn is the BENCHMARK, and the question is:
does ANY of the other models beat it?

    d_k,t = L(benchmark)_t - L(model k)_t                (> 0 where model k is better)
    T     = max(0, max_k sqrt(n) mean(d_k) / omega_k)    omega_k: bootstrap sd of sqrt(n) mean(d_k)
    p-value from the stationary bootstrap, recentred as in Hansen (2005): lower (SPA_l), consistent (SPA_c, the one
    to report) and upper (SPA_u, = White's reality check).

    p < 0.05  -> some other model is significantly better than the benchmark
    p large   -> no model significantly beats it

A naive forecast (realised variance of the last h days) is added to the realised-vol comparisons as a floor.
Block length of the bootstrap: mean max(10, 2h) days for realised vol, 22 for the vol index. B = 2000 draws
(environment SPA_B). The same draws are used for every loss and every benchmark.

    python stat_tests/spa.py [results/.../forecasts.pkl ...]
Writes tests/spa.txt and tests/spa.csv.
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

B = int(os.environ.get("SPA_B", 2000))


def spa(Lb, Lk, IX):
    """Lb: n benchmark losses, Lk: n x K competitor losses, IX: B x n bootstrap indices. Returns (T, p_l, p_c, p_u)."""
    d = Lb[:, None] - Lk
    n, K = d.shape
    dbar = d.mean(0)
    means = C.bootstrap_means(d, IX)
    omega = np.sqrt(n) * means.std(0)
    omega[omega < 1e-15] = 1e-15
    stat = max(0.0, np.max(np.sqrt(n) * dbar / omega))
    thr = -np.sqrt(omega ** 2 / n * 2 * np.log(np.log(n)))
    p = []
    for g in (np.maximum(dbar, 0), np.where(dbar >= thr, dbar, 0.0), dbar):          # lower, consistent, upper
        Z = np.sqrt(n) * (means - g) / omega
        p.append(np.mean(np.maximum(Z.max(1), 0) >= stat))
    return stat, p[0], p[1], p[2]


def run(pk, rng=None):
    rng = rng or np.random.default_rng(12345)
    rows, lines = [], []
    for c in C.cases(pk, naive=True):
        for sname, s in C.subsets(c).items():
            names = list(c["F"])
            IX = C.stationary_indices(int(s.sum()), c["block"], rng, B)
            for lname, lf in c["losses"].items():
                L = np.column_stack([lf(c["y"][s], c["F"][m][s]) for m in names])
                rank = pd.Series(L.mean(0)).rank().to_numpy()
                for j, m in enumerate(names):
                    _, pl, pc, pu = spa(L[:, j], np.delete(L, j, 1), IX)
                    rows.append(dict(index=c["name"], h=c["h"], days=sname, n=int(s.sum()), loss=lname, benchmark=m,
                                     mean_loss=L[:, j].mean(), rank=int(rank[j]), p_SPA_c=pc, p_SPA_l=pl, p_SPA_u=pu))
            print(f"  SPA {c['label']}, {sname}: done", flush=True)
    R = pd.DataFrame(rows)
    R["cell"] = R.apply(lambda z: f"{z.p_SPA_c:5.2f} (#{z['rank']})", axis=1)
    lines.append(f"SPA_c p-value with each model as the benchmark (rank by mean loss); p < 0.05: some other model is significantly better. B = {B}")
    for (ix, h, days), g in R.groupby(["index", "h", "days"], sort=False):
        lines.append(f"\n=== {ix}, {'vol index' if h == 0 else f'h = {h}'}, {days} (n = {g.n.iloc[0]}) ===")
        lines.append(g.pivot_table(index="benchmark", columns="loss", values="cell", aggfunc="first", sort=False).to_string())
    C.write(pk, "spa", "\n".join(lines), R.drop(columns="cell"))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    for pk in C.result_files(sys.argv[1:]):
        run(pk)
