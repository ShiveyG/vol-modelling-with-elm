"""Forecast realised volatility (next 1, 5, 21 days) out of sample: PDV against Guyon-Lekeufack, HAR and the other
benchmarks in MODELS (any subset may be run; names are checked before the run starts).
Expanding window, refitted every January, the following year forecast and scored with QLIKE (the reports).

    python run_realised_vol.py            (or %run run_realised_vol.py in a notebook, from the repository folder)

Markets are listed in data/indices.csv (csv file, MIN_YEARS); choose one with INDEX below or the environment variable INDEX.
Output in results/<name>_realised_vol[_s<k>]/: report.txt, forecasts.pkl, plots/shapes_<name>_h<h>.png, plots/shapes_<name>_summary.txt
(_s<k> only when SEED_OFFSET = k > 0: a repeat of the whole experiment with different random neurons)."""
import os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, HERE)
from pdv import backtest, data, metrics  # noqa: E402

# =============================== SETTINGS ===============================
INDEX = os.environ.get("INDEX", "sp500")           # a name from data/indices.csv
MODELS = ["ELM split",         # the main model: split memories and g fitted jointly at every horizon
          "ELM rank 1",        # one memory for all returns
          "ELM late combination",
          "GL direct", "Fall only PDV-GL",
          "GJR recalibrated",        # GJR-GARCH(1,1) + OLS to each horizon (needs: pip install arch)
          "HAR", "log-HAR",          # also possible: "vol index" (needs a vol-index column)
          # ---- benchmarks from the comparison in Guyon and Lekeufack (2023)
          "GL activity only", "GL 4-factor",                                                     # (pdv/gl.py)
          "ARCH(1000)", "ARCH-TSPL", "QARCH", "ZHawkes",                                          # (pdv/arch_models.py)
          "Quadratic rough Heston", "Threshold EWMA Heston",                                               # (pdv/heston_models.py)
          # ---- further well-known benchmarks
          "LHAR",                    # HAR with leverage (Corsi and Reno 2012)                              (pdv/har.py)
          "GJR-GARCH", "EGARCH", "APARCH"]   # GARCH-implied h-day variance, recalibrated; no `arch` needed (pdv/garch.py)
HORIZONS = [1, 5, 21]
SEEDS = 10         # importance-sampled neuron sets per refit; forecasts are averaged over them
N_S1 = 40          # neurons per network (f and g) in the 3 stage-1 fits that decide where the neurons go
N_I = 40           # neurons per network in the final model (30 drawn by importance + 10 uniform)
LAM = 0.3          # ridge penalty of the final fits (f weights and the probit g weights)
LAM_S1 = 0.3       # ridge penalty of the stage-1 fits
LAM_Z = 10         # penalty on the linear g unit z    (10 = removed in practice; None = same as LAM)
LAM_ABS = 10       # penalty on the linear g unit |z|  (10 = removed; for realised vol it made <= 0.7% difference)
SHAPES = True      # keep f and g of every fit and plot them
ONLY_YEARS = []    # e.g. [2015, 2020] to run only these test years (quick checks); [] = all
WORKERS = None     # parallel processes (one refit year each); None = all cores
SEED_OFFSET = int(os.environ.get("SEED_OFFSET", 0))   # 0 = the reference random neurons; 1, 2, ... = independent repeats
# ========================================================================

if __name__ == "__main__":
    reg = data.registry()
    if INDEX not in reg:
        raise SystemExit(f"{INDEX} is not in data/indices.csv (known: {', '.join(reg)})")
    row = reg[INDEX]
    cfg = dict(name=INDEX, csv=os.path.join(HERE, "data", row["csv"]), min_years=int(row["min_years"]), models=MODELS,
               horizons=HORIZONS, seeds=SEEDS, n_s1=N_S1, n_i=N_I, lam=LAM, lam_s1=LAM_S1, lam_z=LAM_Z, lam_abs=LAM_ABS,
               shapes=SHAPES, only_years=ONLY_YEARS, workers=WORKERS, seed_offset=SEED_OFFSET)
    t0 = time.time()
    D = backtest.run_realised_vol(cfg)
    out = os.path.join(HERE, "results", f"{INDEX}_realised_vol" + (f"_s{SEED_OFFSET}" if SEED_OFFSET else "")); os.makedirs(out, exist_ok=True)
    pickle.dump(D, open(os.path.join(out, "forecasts.pkl"), "wb"))
    txt = metrics.rv_report(D); print(txt); open(os.path.join(out, "report.txt"), "w").write(txt + "\n")
    if SHAPES:
        import plot                                    # shapes_* figures into out/plots/; python plot.py <index> for the rest
        plot.shapes(os.path.join(out, "forecasts.pkl"))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {out}")
