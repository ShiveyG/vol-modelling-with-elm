"""
Year by year: which model wins each test year, and by how much the PDV models beat (or lose to) GL.

For every test year: mean headline loss of every model (QLIKE for realised vol, MSE for the vol index), the winner,
and the % change of each model against Fall only PDV-GL and GL direct with the Diebold-Mariano t inside that year.
Counts at the end: in how many years the main PDV model beats each benchmark, and how often significantly (t < -2).

    python stat_tests/yearly.py [results/.../forecasts.pkl ...]
Writes tests/yearly.txt, tests/yearly.csv and tests/yearly_<case>.png (heat map of % vs Fall only PDV-GL).
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def run(pk):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, lines = [], []
    for c in C.cases(pk):
        ok, models, lf = C.common_days(c), list(c["F"]), c["losses"][c["main"]]
        L = {m: lf(c["y"], c["F"][m]) for m in models}
        years = [Y for Y in sorted(set(c["dates"].year[ok])) if (ok & (c["dates"].year == Y)).sum() >= 40]
        for Y in years:
            s = ok & (c["dates"].year == Y)
            mean = {m: L[m][s].mean() for m in models}
            for m in models:
                row = dict(index=c["name"], h=c["h"], year=Y, n=int(s.sum()), model=m, loss=mean[m], winner=min(mean, key=mean.get))
                for ref in [r for r in C.REFS if r in models]:
                    row[f"% vs {ref}"] = 100 * (mean[m] / mean[ref] - 1)
                    row[f"t vs {ref}"] = C.dm_t(L[m][s] - L[ref][s], c["lags"]) if m != ref else np.nan
                rows.append(row)
        R = pd.DataFrame([r for r in rows if r["index"] == c["name"] and r["h"] == c["h"]])
        lines.append(f"\n=================== {c['label']}: {c['main']} by test year ===================")
        lines.append(R.pivot_table(index="year", columns="model", values="loss").reindex(columns=models).round(4)
                     .assign(winner=R.groupby("year").winner.first()).to_string())
        for ref in [r for r in C.REFS if r in models]:
            R["cell"] = R.apply(lambda z: f"{z[f'% vs {ref}']:+6.1f} [{z[f't vs {ref}']:+.1f}]" if z.model != ref else "", axis=1)
            lines.append(f"\n-- % change vs {ref} (negative = better) [DM t within the year, {c['lags']} lags]")
            lines.append(R.pivot_table(index="year", columns="model", values="cell", aggfunc="first").reindex(
                columns=[m for m in models if m != ref]).to_string())
        p = C.main_pdv(c)
        if p:
            lines.append(f"\n-- {p}: years won against each model (of {len(years)}); in brackets: significantly (t < -2) / significantly lost (t > 2)")
            for o in [m for m in models if m != p]:
                d = [(L[p][ok & (c["dates"].year == Y)], L[o][ok & (c["dates"].year == Y)]) for Y in years]
                ts = [C.dm_t(a - b, c["lags"]) for a, b in d]
                lines.append(f"   vs {o:24s} {sum(a.mean() < b.mean() for a, b in d):2d}   ({sum(t < -2 for t in ts)} / {sum(t > 2 for t in ts)})")
        ref = next((r for r in C.REFS if r in models), None)
        if ref:
            M = R.pivot_table(index="year", columns="model", values=f"% vs {ref}").reindex(columns=[m for m in models if m != ref])
            fig, ax = plt.subplots(figsize=(1.6 * M.shape[1] + 2, 0.32 * M.shape[0] + 1.6))
            lim = max(5, np.nanpercentile(np.abs(M.values), 90))
            ax.imshow(M.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    ax.text(j, i, f"{M.values[i, j]:+.0f}", ha="center", va="center", fontsize=7)
            ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, rotation=30, ha="right", fontsize=8)
            ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index, fontsize=8)
            ax.set_title(f"{c['label']}: {c['main']} % vs {ref} by year (blue = better)", loc="left", fontsize=9)
            fig.tight_layout(); fig.savefig(os.path.join(C.out_dir(pk), f"yearly_{'vix' if c['h'] == 0 else 'h' + str(c['h'])}.png"), dpi=100); plt.close(fig)
    C.write(pk, "yearly", "\n".join(lines), pd.DataFrame(rows))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    for pk in C.result_files(sys.argv[1:]):
        run(pk)
