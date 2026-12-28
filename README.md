# Path-dependent volatility with extreme learning machines

Volatility depends on the path of past returns: falls raise it, and Guyon and Lekeufack (2023) showed that a simple
model built only from past returns explains most of the variation of volatility indices such as the VIX. Their model
fixes in advance how long a past return is remembered (a power law) and how much a return of a given size counts
(linearly or through its square). This repository lets the data choose both.

Volatility is written as a baseline plus a sum over past days of a **response** $g$ (how much a return of a given size
adds) times a **memory** $f$ (how much that contribution still counts after a given number of days). Both functions are
extreme learning machines: small neural networks whose hidden units are drawn at random and frozen, so that fitting
reduces to a sequence of ridge regressions. The main model, `ELM split`, gives falls and rallies separate memories.

The models are compared with 17 other models in the volatility-index task and 19 in the realised-volatility task (two
ablations of the main model, the Guyon-Lekeufack family, including a fall-only variant introduced here, ARCH- and
Hawkes-type models, quadratic rough Heston and EWMA Heston, GJR-GARCH, EGARCH, APARCH and HAR-type models) in seven
equity markets, out of sample from 2010 to 2026, in two tasks:

1. **explaining each market's volatility index** on each day from returns up to and including that day;
2. **forecasting realised volatility** over the next day, week and month.

**Main findings.** Volatility's memory of fear is short and one-sided: falls raise volatility roughly in proportion to
their size and their effect fades within weeks, while rallies add almost nothing to the volatility index and lower the
next day's realised volatility. On the volatility index, `ELM split` and `Fall only PDV-GL` (Guyon-Lekeufack with only
falls in the trend term) are the two most accurate of 18 models; against the original Guyon-Lekeufack model the learned
model is statistically tied overall. In forecasting realised volatility, `ELM split` has the lowest squared error in vol
points on average at every horizon, while the Guyon-Lekeufack models are slightly better on QLIKE one day and one week
ahead. See [GUIDE.md](GUIDE.md), Section 7, and the `results/` folder.

## Repository layout

```
pdv/                     the model and the benchmarks
  model.py               the ELM model: random probit units, features, ridge, rank-1 / split fits, importance sampling
  gl.py                  Guyon-Lekeufack models (GL direct, Fall only PDV-GL, GL activity only, GL 4-factor)
  arch_models.py         ARCH(1000), ARCH-TSPL, QARCH, ZHawkes
  heston_models.py       quadratic rough Heston, threshold EWMA Heston
  garch.py               GJR-GARCH, EGARCH, APARCH, GJR recalibrated
  har.py                 LHAR
  kernel_fit.py          shared fitting tools for the kernel-based benchmarks
  backtest.py            the two out-of-sample experiments
  data.py, metrics.py    data loading, targets, refit calendar; losses and text reports
run_vol_index.py         task 1: explain the volatility index (settings at the top of the file)
run_realised_vol.py      task 2: forecast realised volatility over the next 1, 5 and 21 days
stat_tests/              Diebold-Mariano, SPA, model confidence set, Mincer-Zarnowitz, year by year, episode bootstrap
plot.py                  all figures for one market
make_interactive.py      a self-contained HTML viewer of every market and model
tests/                   checks of the model and the benchmarks on simulated data
data/indices.csv         the list of markets (the price data themselves are not included, see below)
results/                 reference results: reports, test outputs and figures for the seven markets
GUIDE.md                 the model, the estimation and an equation-to-code map
```

## Installation

Python 3.9 or later.

```
pip install -r requirements.txt
```

`arch` is needed only for the `GJR recalibrated` benchmark of the realised-volatility task; `threadpoolctl` is optional
and keeps each worker process on one BLAS thread.

## Data

The price data are **not included** in this repository. Each market needs a CSV file in `data/` with the three columns `date`, `price` and `vol`,
one row per trading day:

```
date,price,vol
2010-01-04,1132.99,20.04
...
```

`price` is the daily close of the price index (not a total-return index) and `vol` the close of its volatility index in
percentage points; `vol` may be empty on days where it is missing, or for a market without a volatility index (then
only the realised-volatility task runs). `data/indices.csv` maps each market name to its file and sets the training and
test years for the seven markets of the reference results:

| name | market | volatility index | file |
|---|---|---|---|
| `sp500` | S&P 500 | VIX | `spx_vix.csv` |
| `dow` | Dow Jones | VXD | `dow_jones.csv` |
| `nasdaq100` | Nasdaq-100 | VXN | `nasdaq100.csv` |
| `dax` | DAX | VDAX | `dax.csv` |
| `sx5e` | Euro Stoxx 50 | VSTOXX | `sx5e.csv` |
| `nky` | Nikkei 225 | Nikkei VI | `nky.csv` |
| `nsei` | Nifty 50 | India VIX | `nifty50.csv` |

## Running

From the repository folder:

```
INDEX=sp500 python run_vol_index.py       # explain the volatility index
INDEX=sp500 python run_realised_vol.py    # forecast realised volatility, h = 1, 5, 21
python stat_tests/run_all_tests.py        # comparison tests on every results/*/forecasts.pkl
python plot.py sp500                      # figures for one market
python make_interactive.py                # results/interactive_vol_index.html
python tests/test_model.py                # checks on simulated data (about a minute)
python tests/test_benchmarks.py
```

On Windows, set the market with `$env:INDEX="sp500"` (PowerShell) or edit `INDEX` at the top of the runner. Each runner
refits every model at the start of every test year on all earlier data; refit years run in parallel, one per core. For
a quick check set `SEEDS = 1` and `ONLY_YEARS = [2015, 2020]` in the runner. `SEED_OFFSET=k` repeats the experiment
with a different draw of the random hidden units.

## Results

`results/<market>_vol_index/` and `results/<market>_realised_vol/` contain, for each market:

- `report.txt`: accuracy of every model by subset of days and year, with Diebold-Mariano tests;
- `tests/`: Diebold-Mariano, SPA, model confidence set, Mincer-Zarnowitz and encompassing, year-by-year and
  episode-bootstrap results (`.txt` to read, `.csv` for analysis);
- `plots/`: the figures made by `plot.py`.

The forecasts themselves (`forecasts.pkl`, about 350 MB in total) and the interactive viewer, which embeds the price
data, are not included; running the two runners recreates them. Figures are included as PDF where both formats exist.
The `code` fingerprint in the first line of each reference report identifies the development version of the code that
produced it; this tidied version gives the same forecasts but a different fingerprint.

## Reference

Guyon, J. and Lekeufack, J. (2023). Volatility is (mostly) path-dependent. *Quantitative Finance* 23(9), 1221-1258.

## Licence

MIT, see [LICENSE](LICENSE).
