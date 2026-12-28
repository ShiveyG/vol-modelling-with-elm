"""Explain the vol index (VIX, VXD, VXN, VDAX, VSTOXX, Nikkei VI, India VIX) on each day from the index's own returns up
to that day: PDV against Guyon-Lekeufack and the other benchmarks in MODELS (any subset may be run; names are checked
before the run starts). Expanding window, refitted every January; the following year explained day by day; least squares
in vol units (VIX / 100), scored in vol-index points.

    python run_vol_index.py            (or %run run_vol_index.py in a notebook, from the repository folder)

Markets are listed in data/indices.csv (csv file, vol_first_test = first test year, 'auto' or empty = no vol index);
choose one with INDEX below or the environment variable INDEX.
Output in results/<name>_vol_index[_tuned | _tuned_yearly][_s<k>]/: report.txt, forecasts.pkl, plots/shapes_<name>_vix.png,
plots/shapes_<name>_summary.txt (and tuning.txt when TUNE is "once" or "yearly": the chosen penalties and the validation scores)"""
import os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, HERE)
from pdv import backtest, data, metrics  # noqa: E402

# =============================== SETTINGS ===============================
INDEX = os.environ.get("INDEX", "sp500")           # a name from data/indices.csv with a vol index
MODELS = ["ELM split",         # the recommended model
          "ELM rank 1", "ELM late combination", "GL direct", "Fall only PDV-GL",
          "RV -> vol index",         # OLS of the vol index on trailing 5 / 22 / 66-day realised vol
          # ---- benchmarks from the comparison in Guyon and Lekeufack (2023)
          "GL activity only",        # GL's Linear(Sigma): b0 + b2 sqrt(R2), no trend term                    (pdv/gl.py)
          "GL 4-factor",             # GL's 4-factor Markovian PDV model: two-exponential kernels             (pdv/gl.py)
          "ARCH(1000)", "ARCH-TSPL", "QARCH", "ZHawkes",                                          # (pdv/arch_models.py)
          "Quadratic rough Heston", "Threshold EWMA Heston",                                               # (pdv/heston_models.py)
          # ---- further well-known benchmarks
          "LHAR",                    # HAR with leverage (Corsi and Reno 2012)                              (pdv/har.py)
          "GJR-GARCH", "EGARCH", "APARCH"]   # GARCH-implied 21-day vol, recalibrated; no `arch` needed     (pdv/garch.py)
SEEDS = 10         # importance-sampled neuron sets per refit; fits are averaged over them
N_S1 = 40          # neurons per network in the 3 stage-1 fits
N_I = 40           # neurons per network in the final model (30 by importance + 10 uniform)
LAM = 0.3          # ridge penalty of the final fits
LAM_S1 = 0.3       # ridge penalty of the stage-1 fits
LAM_Z = 10         # penalty on the linear g unit z (10 = removed)
LAM_ABS = 0.03     # penalty on the linear g unit |z|: 0.03 (lightly penalised) beats removing it, mostly in calm years
SHAPES = True      # keep f and g of every fit and plot them
ONLY_YEARS = []
WORKERS = None
SEED_OFFSET = int(os.environ.get("SEED_OFFSET", 0))   # 0 = the reference random neurons; 1, 2, ... = independent repeats

# ---- tuning of LAM, LAM_Z, LAM_ABS for the PDV models (see backtest.py, "tuning the PDV penalties"):
#      "off"    the settings above are used as they are (the original behaviour)
#      "once"   chosen once, on the years just before the first test year, then fixed for every test year
#      "yearly" chosen again in every refit year, on the years just before that test year (may change from year to year;
#               about 5 times the run time of "off" with the settings below; fewer TUNE_SEEDS / TUNE_VAL_YEARS or a smaller
#               grid make it faster)
TUNE = os.environ.get("TUNE", "off")                 # "off" | "once" | "yearly"; or set the environment variable TUNE
TUNE_LAM = [0.1, 0.3, 1.0]                           # candidate values; every combination is tried (here 3 x 3 x 1 = 9)
TUNE_LAM_Z = [0.03, 0.3, 10]
TUNE_LAM_ABS = [0.03]
TUNE_VAL_YEARS = 3     # validation years: the last 3 calendar years before the first test year ("once") or before each
                       # test year ("yearly")
TUNE_SEEDS = 3         # neuron sets per fit while tuning (fewer than SEEDS, to save time)
TUNE_TOL = 0.02        # keep the default (LAM, LAM_Z, LAM_ABS) unless the best setting's validation MSE is >2% lower
TUNE_MIN_YEARS = 4     # a validation year is used only if at least 4 years of vol-index data come before it
# ========================================================================

if __name__ == "__main__":
    reg = data.registry()
    if INDEX not in reg or not reg[INDEX]["vol_first_test"]:
        raise SystemExit(f"{INDEX}: not in data/indices.csv or no vol index (vol_first_test empty)")
    row = reg[INDEX]
    y0 = "auto" if row["vol_first_test"] == "auto" else int(row["vol_first_test"])
    cfg = dict(name=INDEX, csv=os.path.join(HERE, "data", row["csv"]), first_test_year=y0, models=MODELS, seeds=SEEDS, n_s1=N_S1,
               n_i=N_I, lam=LAM, lam_s1=LAM_S1, lam_z=LAM_Z, lam_abs=LAM_ABS, shapes=SHAPES, only_years=ONLY_YEARS, workers=WORKERS,
               seed_offset=SEED_OFFSET,
               tune=TUNE, tune_grid=[dict(lam=a, lam_z=b, lam_abs=c) for a in TUNE_LAM for b in TUNE_LAM_Z for c in TUNE_LAM_ABS],
               tune_val_years=TUNE_VAL_YEARS, tune_seeds=TUNE_SEEDS, tune_tol=TUNE_TOL, tune_min_years=TUNE_MIN_YEARS)
    t0 = time.time()
    D = backtest.run_vol_index(cfg)
    mode = backtest.tune_mode(cfg)                   # tuned runs go to their own folders: no results are overwritten
    out = os.path.join(HERE, "results", f"{INDEX}_vol_index" + {"off": "", "once": "_tuned", "yearly": "_tuned_yearly"}[mode]
                       + (f"_s{SEED_OFFSET}" if SEED_OFFSET else ""))
    os.makedirs(out, exist_ok=True)
    pickle.dump(D, open(os.path.join(out, "forecasts.pkl"), "wb"))
    txt = metrics.vix_report(D); print(txt); open(os.path.join(out, "report.txt"), "w").write(txt + "\n")
    if D.get("tuning"):
        open(os.path.join(out, "tuning.txt"), "w").write(metrics.tuning_text(D["tuning"], D["cfg"]) + "\n")
    if SHAPES:
        import plot                                    # shapes_* figures into out/plots/; python plot.py <index> for the rest
        plot.shapes(os.path.join(out, "forecasts.pkl"))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {out}")
