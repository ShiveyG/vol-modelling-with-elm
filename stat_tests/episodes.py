"""
Conditional comparison in high-vol periods, with an EPISODE bootstrap.

Days with the vol index at or above a threshold (20, 30, 40) come in a few long episodes (2008, 2011, 2020, ...), so
day-level tests overstate the evidence. Here the days above the threshold are grouped into episodes (a gap of more than
10 trading days starts a new one) and whole episodes are resampled (2000 draws):

    difference = mean over the selected days of L(main PDV) - L(model);  95% interval and share of draws < 0 (PDV better)

Realised vol: the threshold is applied to the vol index at the forecast day (indices without a vol index are skipped).
Vol index: to the vol index itself.

    python stat_tests/episodes.py [results/.../forecasts.pkl ...]
Writes tests/episodes.txt and tests/episodes.csv.
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

THRESHOLDS, DRAWS = (20, 30, 40), 2000


def episodes(days):
    """episode number of each selected day: a new episode starts after a gap of more than 10 trading days"""
    ep = np.zeros(len(days), int)
    ep[1:] = np.cumsum(np.diff(days) > 10)
    return ep


def run(pk, rng=None):
    rng = rng or np.random.default_rng(0)
    rows, lines = [], []
    for c in C.cases(pk):
        p = C.main_pdv(c)
        if p is None or not np.isfinite(c["level"]).any():
            continue
        ok, lf = C.common_days(c), c["losses"][c["main"]]
        L = {m: lf(c["y"], c["F"][m]) for m in c["F"]}
        for thr in THRESHOLDS:
            sel = ok & (np.nan_to_num(c["level"], nan=-1.0) >= thr)
            if sel.sum() < 15:
                continue
            ep = episodes(np.where(sel)[0]); ne = ep.max() + 1
            for m in [m for m in c["F"] if m != p]:
                d = L[p][sel] - L[m][sel]
                sums, cnt = np.bincount(ep, d, ne), np.bincount(ep, None, ne)
                pick = rng.integers(0, ne, (DRAWS, ne))
                bs = sums[pick].sum(1) / cnt[pick].sum(1)
                rows.append(dict(index=c["name"], h=c["h"], threshold=thr, days=int(sel.sum()), episodes=int(ne), pdv=p, model=m,
                                 pct=100 * (L[p][sel].mean() / L[m][sel].mean() - 1), diff=d.mean(),
                                 ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), share_pdv_better=np.mean(bs < 0)))
        R = pd.DataFrame([r for r in rows if r["index"] == c["name"] and r["h"] == c["h"]])
        if R.empty:
            continue
        R["cell"] = R.apply(lambda z: f"{z.pct:+6.1f}%  {z.share_pdv_better:4.0%} [{z.ci_lo:+.3g}, {z.ci_hi:+.3g}]", axis=1)
        lines.append(f"\n=================== {c['label']}: {p} minus each model, {c['main']}, days with vol index >= threshold ===================")
        lines.append("   % change of mean loss (negative = ELM better), share of episode-bootstrap draws where ELM is better, 95% interval of the difference")
        lines.append(R.pivot_table(index=["threshold", "days", "episodes"], columns="model", values="cell", aggfunc="first", sort=False).to_string())
    C.write(pk, "episodes", "\n".join(lines) if lines else "no vol index in this file: nothing to condition on",
            pd.DataFrame(rows) if rows else None)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    for pk in C.result_files(sys.argv[1:]):
        run(pk)
