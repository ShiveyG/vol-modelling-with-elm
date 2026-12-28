"""
pdv/metrics.py - scoring and the text reports.

  QLIKE(y, F) = y/F - log(y/F) - 1     (realised variance y, variance forecast F; 0 when F = y)          [E23]
  Diebold-Mariano t: mean loss difference / its HAC standard error (Bartlett weights)                   [E24]
"""
import numpy as np
import pandas as pd

FL = (1e-4) ** 2 * 252                     # floor on realised variance inside QLIKE (days with no move)


def qlike(y, f):
    y = np.maximum(y, FL)
    return y / f - np.log(y / f) - 1


def dm_t(d, lags):
    """t-statistic of mean(d) with a Bartlett (Newey-West) long-run variance using `lags` lags"""
    u = d - d.mean(); n = len(d); s = u @ u / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return d.mean() / np.sqrt(s / n)


def rv_report(D):
    """realised-vol forecasts: QLIKE, errors in vol points, Mincer-Zarnowitz R2, pairwise DM, QLIKE by year"""
    cfg, models = D["cfg"], D["cfg"]["models"]
    yr = pd.DatetimeIndex(D["dates"]).year.to_numpy(); vix = np.asarray(D["vix"], float)
    ty = yr[1:] if len(yr) > 1 else yr               # dates are forecast origins; the first is the day before the first refit
    lines = [f"{D['name']}: realised vol, expanding window refitted every January; test {ty[0]}-{ty[-1]}; "
             f"{cfg['seeds']} neuron sets of {cfg['n_i']}+{cfg['n_i']} (stage 1 {cfg['n_s1']}+{cfg['n_s1']}, penalty {cfg['lam_s1']}); "
             f"penalty {cfg['lam']}, z unit {cfg['lam_z']}, |z| unit {cfg['lam_abs']}; seed offset {cfg.get('seed_offset', 0)}; "
             f"code {D.get('code_hash', '?')}"]
    P = lines.append; pd.set_option("display.width", 250)
    for h in sorted(D["RV"]):
        y = D["RV"][h]; ok = np.isfinite(y) & np.all([np.isfinite(D["F"][(m, h)]) for m in models], 0); rv = 100 * np.sqrt(y)
        P(f"\n=================== h = {h} days ===================")
        sets = {"all days": ok, "to 2012": ok & (yr <= 2012), "2013 on": ok & (yr >= 2013), "vol index >= 30": ok & (vix >= 30)}
        t = {}
        for k, s in sets.items():
            if s.sum() < 40:
                continue
            for m in models:
                f = 100 * np.sqrt(D["F"][(m, h)][s]); X = np.column_stack([np.ones(s.sum()), f])
                b = np.linalg.lstsq(X, rv[s], rcond=None)[0]; e = rv[s] - X @ b
                t[(k, m)] = {"n": int(s.sum()), "QLIKE": qlike(y[s], D["F"][(m, h)][s]).mean(), "RMSE vol": np.sqrt(np.mean((f - rv[s]) ** 2)),
                             "bias vol": np.mean(f - rv[s]), "R2 (MZ)": 1 - e @ e / np.sum((rv[s] - rv[s].mean()) ** 2), "MZ slope": b[1]}
        P(pd.DataFrame(t).T.round(4).to_string())
        P("\nPairwise QLIKE difference, row minus column (%, negative = row better) [Diebold-Mariano t, h + 5 lags], all days")
        t = {a: {b_: f"{100 * (qlike(y[ok], D['F'][(a, h)][ok]).mean() / qlike(y[ok], D['F'][(b_, h)][ok]).mean() - 1):+.1f} "
                     f"[{dm_t(qlike(y[ok], D['F'][(a, h)][ok]) - qlike(y[ok], D['F'][(b_, h)][ok]), h + 5):+.1f}]"
                 for b_ in models if b_ != a} for a in models}
        P(pd.DataFrame(t).T.reindex(index=models, columns=models).fillna("").to_string())
        P("\nQLIKE by test year")
        P(pd.DataFrame({Y: {m: qlike(y[ok & (yr == Y)], D["F"][(m, h)][ok & (yr == Y)]).mean() for m in models}
                        for Y in sorted(set(yr[ok])) if (ok & (yr == Y)).sum() >= 40}).T.round(3).to_string())
    return "\n".join(lines)


def vix_report(D):
    """vol-index fits: errors in vol points, MSE change against each GL with DM t (22 lags), RMSE and bias by year"""
    cfg, models = D["cfg"], D["cfg"]["models"]
    yr = pd.DatetimeIndex(D["dates"]).year.to_numpy(); y = 100 * D["v"]
    F = {m: 100 * D["F"][m] for m in models}
    ok = np.isfinite(y) & np.all([np.isfinite(F[m]) for m in models], 0)
    note = {"once": " (tuned once before the first test year, see the end of this report)",
            "yearly": " (defaults; the ELM split penalties were re-tuned in every refit year, see the end of this report)"
            }.get(tuning_mode(D.get("tuning")), "")
    lines = [f"{D['name']}: explaining the vol index from past returns; expanding window refitted every January; test {yr[ok][0]}-{yr[ok][-1]}; "
             f"{cfg['seeds']} neuron sets of {cfg['n_i']}+{cfg['n_i']} (stage 1 {cfg['n_s1']}+{cfg['n_s1']}, penalty {cfg['lam_s1']}); "
             f"penalty {cfg['lam']}, z unit {cfg['lam_z']}, |z| unit {cfg['lam_abs']}{note}; "
             f"seed offset {cfg.get('seed_offset', 0)}; code {D.get('code_hash', '?')}", "Errors in vol-index points."]
    P = lines.append; pd.set_option("display.width", 250)
    sets = {"all days": ok, "to 2012": ok & (yr <= 2012), "2013 on": ok & (yr >= 2013), "vol index >= 30": ok & (y >= 30),
            "vol index < 15": ok & (y < 15), "2017": ok & (yr == 2017), "2020-2022": ok & (yr >= 2020) & (yr <= 2022)}
    sets = {k: s for k, s in sets.items() if s.sum() >= 40}
    t = {}
    for k, s in sets.items():
        for m in models:
            e = F[m][s] - y[s]
            t[(k, m)] = {"n": int(s.sum()), "RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)), "bias": e.mean(),
                         "R2": 1 - e @ e / np.sum((y[s] - y[s].mean()) ** 2), "corr": np.corrcoef(F[m][s], y[s])[0, 1]}
    P(pd.DataFrame(t).T.round(3).to_string())
    for ref in [m for m in ("GL direct", "Fall only PDV-GL") if m in models]:
        P(f"\nMSE change vs {ref} (%, negative = better) [Diebold-Mariano t, 22 lags]")
        t = {}
        for k, s in sets.items():
            lr = (F[ref][s] - y[s]) ** 2
            t[k] = {m: f"{100 * (np.mean((F[m][s] - y[s]) ** 2) / lr.mean() - 1):+.1f} [{dm_t((F[m][s] - y[s]) ** 2 - lr, 22):+.1f}]"
                    for m in models if m != ref}
        P(pd.DataFrame(t).T.to_string())
    years = [Y for Y in sorted(set(yr[ok])) if (ok & (yr == Y)).sum() >= 40]
    P("\nRMSE by year (vol points)")
    P(pd.DataFrame({Y: {m: np.sqrt(np.mean((F[m][ok & (yr == Y)] - y[ok & (yr == Y)]) ** 2)) for m in models} for Y in years}).T.round(2).to_string())
    P("\nbias by year (forecast minus vol index, vol points)")
    P(pd.DataFrame({Y: {m: np.mean(F[m][ok & (yr == Y)] - y[ok & (yr == Y)]) for m in models} for Y in years}).T.round(2).to_string())
    if D.get("tuning"):
        P("\n" + tuning_text(D["tuning"], cfg))
    return "\n".join(lines)


def tuning_mode(tu):
    """None (no tuning), 'once' or 'yearly' (results saved before the yearly option have no 'mode' and were 'once')"""
    if not tu:
        return None
    return tu.get("mode", "once")


def tuning_text(tu, cfg):
    """the tuning section of the report (and tuning.txt), for either tuning mode"""
    return tuning_yearly_report(tu, cfg) if tuning_mode(tu) == "yearly" else tuning_report(tu, cfg)


def tuning_yearly_report(tu, cfg):
    """the yearly re-tuning of the ELM split penalties: the setting chosen in every refit year and its validation RMSE"""
    d, grid = tu["default"], tu["grid"]
    keys = [(g["lam"], g["lam_z"], g["lam_abs"]) for g in grid]
    lines = ["Tuning of the ELM split penalties, redone in every refit year on the years just before it (no test day used)",
             f"  every refit: the {cfg.get('tune_val_years', '?')} years before the test year are validation years, each explained "
             f"by ELM split fitted on all earlier days ({cfg.get('tune_seeds', '?')} neuron sets per fit)",
             f"  rule: lowest validation MSE, but the default (lam {d['lam']}, lam_z {d['lam_z']}, lam_abs {d['lam_abs']}) is kept "
             f"unless the best is more than {100 * tu['tol']:.0f}% lower in MSE"]
    rows, prev, changes = [], None, 0
    for t in tu["years"]:
        ch = t["chosen"]
        k = (ch["lam"], ch["lam_z"], ch["lam_abs"])
        row = {"test year": t["year"],
               "validation": f"{t['val_years'][0]}-{t['val_years'][-1]}" if t["val_years"] else "none usable",
               "lam": ch["lam"], "lam_z": ch["lam_z"], "lam_abs": ch["lam_abs"]}
        if t.get("rmse") is None:
            row.update({"val RMSE chosen": np.nan, "val RMSE default": np.nan, "note": "default (too little data)"})
        else:
            row.update({"val RMSE chosen": round(float(t["rmse"][keys.index(k)]), 3),
                        "val RMSE default": round(float(t["rmse"][keys.index((d["lam"], d["lam_z"], d["lam_abs"]))]), 3),
                        "note": "default kept" if t["kept_default"] else "changed"})
        if prev is not None and k != prev:
            changes += 1
        prev = k
        rows.append(row)
    lines.append(pd.DataFrame(rows).to_string(index=False))
    counts = pd.Series([f"lam {r['lam']}, lam_z {r['lam_z']}, lam_abs {r['lam_abs']}" for r in rows]).value_counts()
    lines.append("  how often each setting was chosen: " + "; ".join(f"{s}: {n}" for s, n in counts.items()))
    lines.append(f"  the chosen setting changed {changes} times over {len(rows)} refit years")
    return "\n".join(lines)


def tuning_report(tu, cfg):
    """the one-off tuning of the ELM split penalties (backtest.tune_vol_index): validation RMSE of every setting"""
    ch = tu["chosen"]
    lines = ["Tuning of the ELM split penalties, done once before the first test year (no test day used)"]
    if tu.get("rmse") is None:
        lines.append(f"  no validation year had enough data (skipped: {tu.get('skipped_years')}); default kept: "
                     f"lam {ch['lam']}, lam_z {ch['lam_z']}, lam_abs {ch['lam_abs']}")
        return "\n".join(lines)
    ys = tu["val_years"]
    lines.append(f"  validation years {', '.join(map(str, ys))}: each explained by ELM split fitted on all earlier days "
                 f"({cfg.get('tune_seeds', '?')} neuron sets per fit); skipped (too little data): {tu['skipped_years'] or 'none'}")
    lines.append(f"  rule: lowest validation MSE over these years, but the default is kept unless the best is more than "
                 f"{100 * tu['tol']:.0f}% lower in MSE")
    rows = []
    for i, g in enumerate(tu["grid"]):
        row = {"lam": g["lam"], "lam_z": g["lam_z"], "lam_abs": g["lam_abs"], "val RMSE": round(float(tu["rmse"][i]), 3)}
        row.update({f"RMSE {Y}": round(float(tu["fold_rmse"][i][k]), 3) for k, Y in enumerate(ys)})
        row["note"] = " ".join(s for s, c in (("default", g == tu["default"]), ("best", i == tu["best"]), ("CHOSEN", g == ch)) if c)
        rows.append(row)
    lines.append(pd.DataFrame(rows).to_string(index=False))
    lines.append(f"  chosen: lam {ch['lam']}, lam_z {ch['lam_z']}, lam_abs {ch['lam_abs']}"
                 f"{' (default kept: the best setting was within the tolerance)' if tu['kept_default'] else ''}")
    return "\n".join(lines)
