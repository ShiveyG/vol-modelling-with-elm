"""
Diebold-Mariano tests: is the mean loss of model A different from that of model B?

    d_t = L(A)_t - L(B)_t,     t = mean(d) / sqrt(HAC variance of mean(d))      (Bartlett weights)
    lags: h + 5 for realised vol (h-day targets overlap), 22 for the vol index (errors are persistent)

Reported as the % change in mean loss (negative = A better) with the t in brackets; |t| > 2 is significant at about 5%.

    python stat_tests/dm.py [results/.../forecasts.pkl ...]       (default: every results/*/forecasts.pkl)
Writes tests/dm.txt and tests/dm.csv next to each forecasts.pkl.
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def run(pk):
    rows, lines = [], []
    for c in C.cases(pk):
        S, models = C.subsets(c), list(c["F"])
        for sname, s in S.items():
            for lname, lf in c["losses"].items():
                L = {m: lf(c["y"][s], c["F"][m][s]) for m in models}
                for a in models:
                    for b in models:
                        if a != b:
                            rows.append(dict(index=c["name"], h=c["h"], days=sname, n=int(s.sum()), loss=lname, model=a, vs=b,
                                             pct=100 * (L[a].mean() / L[b].mean() - 1), t=C.dm_t(L[a] - L[b], c["lags"])))
        R = pd.DataFrame(rows)
        R = R[(R["index"] == c["name"]) & (R.h == c["h"]) & (R.loss == c["main"])]
        cell = lambda z: f"{z.pct:+6.1f} [{z.t:+.1f}]"
        lines.append(f"\n=================== {c['label']}: {c['main']}, % change of row vs column (negative = row better) [DM t, {c['lags']} lags] ===================")
        for ref in [r for r in C.REFS if r in models]:
            t = R[R.vs == ref].assign(cell=lambda d: d.apply(cell, axis=1))
            lines.append(f"\n-- against {ref}, by subset of days")
            lines.append(t.pivot_table(index="model", columns="days", values="cell", aggfunc="first").reindex(
                index=[m for m in models if m != ref], columns=list(S)).to_string())
        t = R[R.days == "all days"].assign(cell=lambda d: d.apply(cell, axis=1))
        lines.append("\n-- all pairs, all days")
        lines.append(t.pivot_table(index="model", columns="vs", values="cell", aggfunc="first").reindex(index=models, columns=models).fillna("").to_string())
    C.write(pk, "dm", "\n".join(lines), pd.DataFrame(rows))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    for pk in C.result_files(sys.argv[1:]):
        run(pk)
