"""
Model Confidence Set (Hansen, Lunde & Nason 2011): the set of models that cannot be distinguished from the best.

Start from all models; test "all remaining models have the same mean loss"; if rejected, drop the worst and repeat.
Each model's MCS p-value is the running maximum of the elimination p-values; it is in the 90% MCS if p >= 0.10.
Two statistics:
    T_R    range: the largest pairwise |mean(L_i - L_j)| / sd, and the model with the largest t against the others is dropped
    T_max  each model against the average of the set
Same losses, subsets, naive forecast and stationary bootstrap as spa.py.

    python stat_tests/mcs.py [results/.../forecasts.pkl ...]
Writes tests/mcs.txt and tests/mcs.csv.
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from spa import B  # noqa: E402


def mcs(L, IX, stat="R"):
    """L: n x K losses, IX: B x n bootstrap indices. Returns the MCS p-value of every model."""
    n, K = L.shape
    Lbar = L.mean(0)
    Lb = C.bootstrap_means(L, IX, 200)
    alive, pval, running = list(range(K)), np.zeros(K), 0.0
    while len(alive) > 1:
        a = np.array(alive); m = Lbar[a]; mb = Lb[:, a]
        if stat == "R":
            d = m[:, None] - m[None, :]; db = mb[:, :, None] - mb[:, None, :]
            sd = db.std(0); np.fill_diagonal(sd, 1.0); t = d / sd
            T = np.abs(t).max(); Tb = np.abs((db - d) / sd).max((1, 2))
            worst = int(np.argmax(t.max(1)))
        else:
            d = m - m.mean(); db = mb - mb.mean(1, keepdims=True)
            sd = db.std(0); t = d / sd
            T = t.max(); Tb = ((db - d) / sd).max(1)
            worst = int(np.argmax(t))
        running = max(running, float(np.mean(Tb >= T)))
        pval[a[worst]] = running
        alive.remove(a[worst])
    pval[alive[0]] = 1.0
    return pval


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
                pR, pM = mcs(L, IX, "R"), mcs(L, IX, "max")
                for j, m in enumerate(names):
                    rows.append(dict(index=c["name"], h=c["h"], days=sname, n=int(s.sum()), loss=lname, model=m, rank=int(rank[j]),
                                     p_MCS_R=pR[j], p_MCS_max=pM[j]))
            print(f"  MCS {c['label']}, {sname}: done", flush=True)
    R = pd.DataFrame(rows)
    R["cell"] = R.apply(lambda z: ("*" if z.p_MCS_R >= 0.10 else " ") + f"{z.p_MCS_R:4.2f}/{z.p_MCS_max:4.2f} (#{z['rank']})", axis=1)
    lines.append(f"MCS p-values T_R / T_max (rank by mean loss); * = in the 90% MCS by T_R. B = {B}")
    for (ix, h, days), g in R.groupby(["index", "h", "days"], sort=False):
        lines.append(f"\n=== {ix}, {'vol index' if h == 0 else f'h = {h}'}, {days} (n = {g.n.iloc[0]}) ===")
        lines.append(g.pivot_table(index="model", columns="loss", values="cell", aggfunc="first", sort=False).to_string())
    C.write(pk, "mcs", "\n".join(lines), R.drop(columns="cell"))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    for pk in C.result_files(sys.argv[1:]):
        run(pk)
