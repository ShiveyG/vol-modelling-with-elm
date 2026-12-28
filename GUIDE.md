---
title: "Path-dependent volatility with random probit networks: model, estimation and code guide"
geometry: margin=2.2cm
fontsize: 10pt
colorlinks: true
---

# 0. What this package does

We model volatility as a function of the path of past returns, in the spirit of Guyon and Lekeufack (GL), but without
choosing the functional form by hand: two small random neural networks learn **how long** the market remembers a return
(the memory $f$) and **how strongly** a return of a given size and sign moves volatility (the response $g$).

The models are used for two tasks, on seven equity markets: S&P 500, Dow Jones, Nasdaq-100, DAX, Euro Stoxx 50,
Nikkei 225 and Nifty 50.

1. **Explaining the vol index** (VIX, VXD, VXN, VDAX, VSTOXX, Nikkei VI, India VIX) on each day from the index's own
   returns up to and including that day, as GL do. Scored with the squared error in vol-index points.
2. **Forecasting realised volatility** over the next $h = 1, 5, 21$ trading days. Scored with QLIKE and with the squared
   error in vol points.

Everything is out of sample: an expanding window, refitted on the first trading day of every January (from 2010 in the
reference results), used unchanged for the rest of that year.

**The main model** is `ELM split` in both tasks: split memories for falls and rallies and one response $g$, fitted
jointly.

| Task | Penalties |
|---|---|
| Vol index | $\lambda = 0.3$; $z$ removed ($\lambda_z = 10$); $\lambda_{\lvert z\rvert} = 0.03$ |
| Realised vol | $\lambda = 0.3$; linear units $z$, $\lvert z\rvert$ removed ($\lambda_z = \lambda_{\lvert z\rvert} = 10$) |

The runners also fit `ELM rank 1` and `ELM late combination` as ablations.

**Files.** The model itself is in one file, `pdv/model.py`. Every equation below carries a tag `[E1]`, `[E2]`, ... and
the same tag appears in the code next to the line that implements it. Section 8 is the full map.

| File | Contents |
|---|---|
| `pdv/model.py` | **the model**: neurons, features, ridge, rank-1 / split / late-combination fits, importance sampling |
| `pdv/gl.py` | Guyon-Lekeufack benchmarks (GL direct, Fall only PDV-GL, GL activity only, GL 4-factor) |
| `pdv/arch_models.py` | ARCH(1000), ARCH-TSPL, QARCH, ZHawkes |
| `pdv/heston_models.py` | quadratic rough Heston, threshold EWMA Heston |
| `pdv/har.py` | LHAR |
| `pdv/garch.py` | GJR-GARCH, EGARCH, APARCH; GJR recalibrated (needs the `arch` package) |
| `pdv/kernel_fit.py` | shared fitting tools for the kernel-based benchmarks |
| `pdv/data.py` | returns, realised-variance targets, refit calendar, the market list |
| `pdv/backtest.py` | the two out-of-sample experiments (calls the fits; no model logic of its own) |
| `pdv/metrics.py` | QLIKE, Diebold-Mariano, the text reports |
| `run_vol_index.py`, `run_realised_vol.py` | settings at the top + run + report |
| `plot.py` | all figures for one market (`python plot.py sp500`) |
| `make_interactive.py` | one self-contained HTML viewer of every market and model |
| `stat_tests/` | forecast-comparison tests on the results: Diebold-Mariano, SPA, MCS, Mincer-Zarnowitz, year by year, episode bootstrap (Section 6.3) |
| `tests/` | checks of the model and the benchmarks on simulated data |
| `data/indices.csv` | the list of markets: data file, training years, vol-index start (Section 11) |

# 1. Data and notation

Prices $P_t$ (daily closes), daily log returns and standardised returns

$$r_t = \log(P_t / P_{t-1}), \qquad z_t = r_t / s_r \tag{E1}$$

$s_r$ is the standard deviation of daily returns **before the first test year** (fixed for the whole run; no
look-ahead). Volatilities are annualised and in vol units (0.20 = 20%). $L = 1000$ trading days (about four years) is the
memory window. $\Phi$ is the standard normal CDF.

# 2. The model

## 2.1 Rank 1

$$\sigma_t = a + \sum_{\ell=0}^{L-1} f(\ell)\, g(r_{t-\ell}) \tag{E2}$$

Each past return $r_{t-\ell}$ is first passed through the **response function** $g$ (how much a return of this size and
sign matters) and then weighted by the **memory** $f(\ell)$ (how much it still matters $\ell$ days later). GL is a special
case with $g$ restricted to $\{r, r^2\}$ and $f$ a power law (Section 6.1).

## 2.2 The two networks

Both $f$ and $g$ are one-hidden-layer networks with probit activations. **The hidden units are drawn at random and frozen;
only the output weights are estimated.** This makes the model linear in each set of weights, which is what makes the
estimation in Section 3 a sequence of ridge regressions.

**Memory** ($n_f$ units, output weights $\alpha$):

$$f(\ell) = \sum_{i=1}^{n_f} \alpha_i F_i(\ell), \qquad F_i(\ell) = \Phi\big(w_i (u_\ell - m_i)\big), \qquad u_\ell = \frac{\log(1+\ell)}{\log L} \tag{E3}$$

The units live on a log-lag scale $u_\ell \in [0,1]$, so they can resolve both the first few days and lags of several
years. Centres $m_i \sim U(-0.1, 1)$, slopes $|w_i| \sim U(2, 15)$ with random sign; a combination of such steps can make
decays, plateaus and humps.

**Response** ($n_g$ probit units plus two linear units, output weights $\beta$):

$$\begin{aligned} g(r) &= \sum_{j=1}^{n_g+2} \beta_j G_j(r), \\ G_j(r) &= \Phi\big(v_j (z - c_j)\big) - \Phi(-v_j c_j)\ \ (j \le n_g), \qquad G_{n_g+1} = z,\ \ G_{n_g+2} = |z| \end{aligned} \tag{E4}$$

with $z = r / s_r$. Centres $c_j \sim U(-4, 4)$ (in standard deviations), slopes $|v_j| \sim U(0.5, 3)$ with random sign.
The shift $\Phi(-v_j c_j)$ makes every unit zero at $r = 0$, so $g(0) = 0$: a day with no move adds nothing. Probit
units saturate for large $|z|$; the linear units $z$ and $|z|$ let $g$ keep growing beyond the returns seen in training.
In the final models $z$ is removed and $|z|$ is either removed (realised vol) or lightly penalised (vol index), see 3.4.

**Code:** `model.py`, class `Neurons` (`F`, `G`).

## 2.3 The feature tensor: why the fit is easy

Substituting (E3) and (E4) into (E2):

$$\sigma_t = a + \sum_{i,j} \alpha_i \beta_j X_t[i,j] = a + \alpha^\top X_t \beta, \qquad X_t[i,j] = \sum_{\ell=0}^{L-1} F_i(\ell)\, G_j(r_{t-\ell}) \tag{E5}$$

$X_t$ is an $n_f \times (n_g+2)$ matrix computed once from the data (each column of $G$ convolved with each lag unit
$F_i$; a causal convolution, so $X_t$ uses returns up to day $t$ only). The model is **bilinear**: linear in $\alpha$
for fixed $\beta$ and linear in $\beta$ for fixed $\alpha$.

**Code:** `model.py`, `features(..., split=False)`; `X_beta`, `X_alpha` give $X_t\beta$ and $X_t^\top\alpha$.

## 2.4 Split memories

Falls and rallies may be remembered differently (a crash keeps vol high for months; a rally's effect fades quickly).
The split model gives them separate memories but **one shared response** $g$:

$$\sigma_t = a + \sum_{\ell} f_-(\ell)\, g(r_{t-\ell})\, 1\{r_{t-\ell} < 0\} + \sum_{\ell} f_+(\ell)\, g(r_{t-\ell})\, 1\{r_{t-\ell} > 0\} \tag{E6}$$

In matrix form, with the feature tensor built separately from falls and from rallies,

$$\sigma_t = a + \alpha_-^\top X^-_t \beta + \alpha_+^\top X^+_t \beta, \qquad X^\pm_t[i,j] = \sum_{\ell} F_i(\ell)\, G_j(r_{t-\ell})\, 1\{\pm r_{t-\ell} > 0\} \tag{E7}$$

and $X^- + X^+ = X$ (because $G(0) = 0$). Note that rank 1 can already respond differently to falls and rallies **in
size** (through the shape of $g$ on $z<0$ and $z>0$); split adds different **timing**.

**Code:** `model.py`, `features(..., split=True)` returns $(X^-, X^+)$; `predict_split`.

## 2.5 What is and is not identified

Only the products matter: $(\alpha, \beta)$ and $(k\alpha, \beta/k)$ give the same $\sigma$ for any $k \ne 0$,
including $k<0$. So the sign and scale of $g$ alone mean nothing; only $f \cdot g$ does. In split, $(\alpha_-,
\alpha_+, \beta) \to (k\alpha_-, k\alpha_+, \beta/k)$ is the only freedom (one common $k$), so the **relative** size of
the two memories is identified. The ridge penalty picks one balanced scaling. This is why the shape plots
(`plot.py`) show

* $g$ normalised so that $g(-3) = 1$ (shape only),
* the **lag-0 impact** $f(0)\,g(z)$: vol points one day's return $z$ adds to the next forecast,
* the **steady state** $\sum_\ell f(\ell)\, g(z)$: vol points added if every day had return $z$ (split: $\sum f_-$ for
  $z<0$, $\sum f_+$ for $z>0$).

## 2.6 Late combination

`ELM late combination` splits the response into a nonlinear part (the probit units, without $z$ and $|z|$) and a
linear part in the signed return $z$, each with its own memory (separate output weights on the same memory units):
$\sigma_t = a + \alpha_g^\top X^g_t \beta_g + \alpha_z^\top X^z_t \beta_z$. The two parts are combined only at the end,
each with its own timing. It is reported as an ablation. **Code:** `model.py`, `features_late`, `fit_late`, `predict_late`.

# 3. Estimation

All estimation is ridge regression. The only nonlinearity is the bilinear product $\alpha^\top X \beta$, handled by
alternating between the two linear problems.

## 3.1 Ridge regression on standardised columns

For a design matrix $D$ (rows = training days) and target $y$:

$$\min_{a,\,c}\ \sum_t (y_t - a - D_t c)^2 + n \sum_k \lambda_k\, \mathrm{sd}_k^2\, c_k^2 \tag{E8}$$

i.e. every column is standardised (mean 0, sd 1) before it is penalised, so $\lambda$ means the same whatever the units
of a feature; the intercept is not penalised. $\lambda_k$ can differ by column, which is how the linear units of $g$
get their own penalties. Solved in closed form: $\tilde c = (Z^\top Z + n\,\mathrm{diag}\,\lambda)^{-1} Z^\top (y -
\bar y)$ on the standardised $Z$, then mapped back.

Note that $y$ is **not** standardised, so the strength of a given $\lambda$ depends on the scale of the target (vol
units, about 0.1-0.3). With $\lambda = 0.3$ the shrinkage is substantial; this is deliberate, the networks have 80+ free
weights each and the targets are noisy.

**Code:** `model.py`, `ridge`. Penalty vector for $g$: `g_penalties`.

## 3.2 Rank 1: relaxed problem, SVD start, alternating ridge

Target: $y_t = \sqrt{RV(t,h)}$ for realised vol (Section 5.1), $y_t = \mathrm{VIX}_t/100$ for the vol index. The
problem

$$\min_{a,\alpha,\beta} \sum_{t \in \text{train}} \big(y_t - a - \alpha^\top X_t \beta\big)^2 + \text{penalties} \tag{E9}$$

is not convex (bilinear), so the starting point matters. Three steps:

**Relaxed problem.** Replace $\alpha\beta^\top$ by a free $n_f \times (n_g+2)$ matrix $C$. The model
$\sigma_t = a + \sum_{ij} C_{ij} X_t[i,j]$ is linear: one ridge regression on the $n_f(n_g+2)$ flattened features. Column
$(i,j)$ gets the penalty of $g$-column $j$.

$$\hat C = \arg\min_C \sum_t \big(y_t - a - \langle C, X_t\rangle\big)^2 + \text{penalties} \tag{E10}$$

**SVD start.** The best rank-1 approximation of $\hat C$: $\hat C \approx s_1 u_1 v_1^\top$, start from
$\alpha = u_1\sqrt{s_1}$, $\beta = v_1\sqrt{s_1}$. **(E11)**

**Alternating ridge (ALS).** Repeat:

$$\begin{aligned} \alpha\text{-step:}&\ \ \text{ridge of } y \text{ on } D_t = X_t\beta \quad (n_f \text{ columns, penalty } \lambda) \\ \beta\text{-step:}&\ \ \text{ridge of } y \text{ on } D_t = X_t^\top\alpha \quad (n_g+2 \text{ columns, penalties } \lambda_g) \end{aligned} \tag{E12}$$

re-estimating the intercept each time; stop at the first step that does not lower the in-sample MSE (relative
improvement below $10^{-10}$), or after 200 steps. Because columns are standardised, the penalty on $\alpha$ depends on
$\beta$ and vice versa, so this is a sequence of ridge regressions rather than descent on one fixed objective.

**Code:** `model.py`, `fit_rank1` (the three steps are marked [E10], [E11], [E12]).

## 3.3 Split: joint alternating ridge

Start from $\beta$ of the rank-1 fit on the same data, then alternate

$$\begin{aligned} \alpha\text{-step:}&\ \ \text{one ridge on } D_t = [X^-_t\beta,\ X^+_t\beta] \ \ (2n_f \text{ columns}) \ \to\ (\alpha_-, \alpha_+) \\ \beta\text{-step:}&\ \ \text{one ridge on } D_t = X^{-\top}_t\alpha_- + X^{+\top}_t\alpha_+ \end{aligned} \tag{E13}$$

with the same stopping rule. The rank-1 fit is therefore always run first; it is both a model of its own and the start
of split.

**Code:** `model.py`, `fit_split`; called in `backtest.py` right after `fit_rank1`.

## 3.4 All penalties in one place

| Penalty | On | Realised vol | Vol index | Where set |
|---|---|---|---|---|
| $\lambda$ | $f$ weights ($\alpha$, $\alpha_\pm$) and probit $g$ weights, final fits | 0.3 | 0.3 | `LAM` |
| $\lambda_z$ | the linear unit $z$ of $g$ | 10 (removed) | 10 (removed) | `LAM_Z` |
| $\lambda_{\lvert z\rvert}$ | the linear unit $\lvert z\rvert$ of $g$ | 10 (removed) | 0.03 | `LAM_ABS` |
| $\lambda_{S1}$ | all weights of the stage-1 fits (Section 4) | 0.3 | 0.3 | `LAM_S1` |

"10 = removed": on standardised columns a penalty 30 times the others makes the unit's contribution negligible. We
checked in the first experiments that removing $z$ and $|z|$ completely changes the 21-day QLIKE by at most 0.7%; for
the vol index, removing $|z|$ makes the fit worse, so it is kept with a small penalty. Why $|z|$ helps for the vol
index: it lets $g$ dip slightly for small moves, which lets the model bring the VIX level down in calm years. The
penalties were fixed from earlier experiments. For the vol index, `run_vol_index.py` can also choose them on the last
training years (`TUNE = "once"` or `"yearly"`, off by default); this gave mostly noise, so the reference results use the
fixed penalties.

# 4. Importance sampling of the hidden units

**Why.** With uniformly random units many are wasted: $g$ units centred where there are almost no returns, $f$ units
whose step lies where it does not matter. More units would help, but each one adds a weight to estimate. Importance
sampling keeps the number of units fixed (40 + 40) but places them where earlier fits found them useful.

**Stage 1 (exploration).** Three sets of $40+40$ **uniform** random units (seeds 0, 1, 2). For each set and each target
(each horizon $h$ for realised vol; the vol index for the vol-index task) fit a rank-1 model by (E10)-(E12) on the
training window, with one plain penalty $\lambda_{S1} = 0.3$ on all weights. **(E14)**

**Importance.** Every hidden unit gets a score = |its output weight| $\times$ how much it varies over the range of
interest:

$$I^g_j = |\hat\beta_j| \cdot \Big(\max_{z\in[-4,4]} G_j(z) - \min_{z\in[-4,4]} G_j(z)\Big), \qquad I^f_i = |\hat\alpha_i| \cdot \Big(\max_\ell F_i(\ell) - \min_\ell F_i(\ell)\Big) \tag{E15}$$

A unit matters only if the fit gave it weight **and** it actually moves where the data are. The units of all stage-1
fits (3 sets $\times$ number of targets) are pooled and the scores normalised to probabilities. Only probit units are
scored; the two linear units are always present.

**Stage 2 (the final units).** Draw 10 sets of $40+40$ units. In each set, 30 $g$ units and 30 $f$ units are drawn from
the pools with probability $\propto$ importance, then **jittered** so that sets differ:

$$c = c_k + 0.3\,\varepsilon, \quad v = v_k\, e^{0.2\varepsilon}, \quad m = m_k + 0.05\,\varepsilon, \quad w = w_k\, e^{0.2\varepsilon}, \qquad \varepsilon \sim N(0,1) \tag{E16}$$

The remaining 10 units of each network are fresh uniform draws (25%, so the model can still use regions stage 1
missed). Each of the 10 sets is fitted separately (Section 3) and **the forecasts are averaged over the 10 sets** (an
ensemble; this also smooths the randomness of the units). The random numbers depend on the refit's index $j$ and the
set $s$ (`default_rng(10000 j + s)`), so every run is reproducible and every refit year gets its own draws.

Stage 1 is redone at every refit on that refit's training window, so the units move as the data grow.

**Code:** `model.py`, `importance_neurons` (stage 1, importance and stage 2 are marked [E14]-[E16]).

# 5. The experiments

## 5.1 Realised volatility

**Target.** Annualised realised variance over the next $h$ days, known at $t+h$:

$$RV(t,h) = \frac{252}{h} \sum_{i=1}^{h} r_{t+i}^2 \tag{E17}$$

The ELM and GL models are fitted to $y_t = \sqrt{RV(t,h)}$ (vol units), each horizon separately. ELM forecasts are made
positive smoothly,

$$\sigma^+ = \sqrt{\sigma^2 + 0.02^2} \tag{E18}$$

**Calendar and no look-ahead.** Refit day $R_0$ = first trading day of January. Training rows for horizon $h$:

$$\text{train}_h = \{t : L-1 \le t \le R_0 - 1 - h,\ RV(t,h) \text{ observed and } > 0\} \tag{E19}$$

so every target used ends before the refit day. Forecast origins: the close of $R_0 - 1$ up to the day before the next
refit. First test year = (year of day 1000) + `MIN_YEARS` + 1, so every training window has at least `MIN_YEARS` years
of targets after the 1000-day burn-in.

**From vol to variance.** QLIKE scores variance, so each vol forecast (for ELM: the average of $\sigma^+$ over the 10
sets) is turned into a variance with the level of the training window, then floored and capped (the same for **every**
model):

$$F_t = \max\!\Big(\bar\sigma_t^2\, \frac{\mathrm{mean}_{\text{train}}(RV)}{\mathrm{mean}_{\text{train}}(\bar\sigma^2)},\ 0.05\,\mathrm{mean}_{\text{train}}(RV)\Big), \qquad F_t \le 4 \max_{\text{train}} RV \tag{E20}$$

**Code:** `backtest.py`, `_rv_task` (one refit year): training rows (E19), then GL, HAR, ELM, `put` (E20).

## 5.2 The vol index

Target $y_t = \mathrm{VIX}_t / 100$ on the **same** day: $\sigma_t$ explains today's index from returns up to and
including today. Training days: all days $L-1 \le t < R_0$ with an observed index; explained days: every day of the
refit year. Least squares in vol units; no positivity transform and no variance conversion (the fit is linear). The
importance sampling uses the vol index as its single stage-1 target. **(E22)**

**Code:** `backtest.py`, `_vix_task`.

# 6. Benchmarks and scoring

## 6.1 Guyon-Lekeufack

$$\begin{aligned} \sigma_t &= b_0 + b_1 R_{1,t} + b_2 \sqrt{R_{2,t}}, \\ R_{1,t} &= \sum_\ell K_1(\ell)\, x_{t-\ell}, \quad R_{2,t} = \sum_\ell K_2(\ell)\, r_{t-\ell}^2, \quad K(\ell) \propto (\ell/252 + \delta)^{-\alpha} \end{aligned} \tag{E21}$$

with $\sum_\ell K(\ell)/252 = 1$. **GL direct**: $x = r$. **Fall only PDV-GL**: $x = \min(r, 0)$, only falls move the
trend term. Sign restrictions as in GL: $b_1 \le 0$, $b_2 \ge 0$. Fitted by least squares on the same target and days
as ELM: for given kernel parameters $(\alpha_1, \delta_1, \alpha_2, \delta_2)$ the $b$'s are a constrained linear least
squares, so Nelder-Mead searches only over the four kernel parameters (inside bounds, through a logistic transform),
from six starting points; the best is kept. **Code:** `gl.py`, `fit_gl`.

Other benchmarks: **GJR recalibrated** (GJR-GARCH(1,1) with Student-t errors, fitted by quasi maximum likelihood on the
window's daily returns, its one-day variance then mapped to each horizon by OLS of $RV(t,h)$ on it; `garch.py`),
**HAR** (OLS of $RV(t,h)$ on $r_t^2$ and the 5- and 22-day means of $r^2$), **log-HAR** (the same in logs, with the
$e^{s^2/2}$ correction), and for the vol index **RV $\to$ vol index** (OLS on trailing 5/22/66-day realised vol).

## 6.1a Further benchmarks (both tasks)

The comparison set of Guyon and Lekeufack (2023), plus HAR with leverage and three GARCH models. All are refitted every
January on the same expanding window and training days as ELM and GL, and run in both tasks (names as in `MODELS`):

| model | equation | code |
|---|---|---|
| GL activity only | $\sigma_t = b_0 + b_2\sqrt{R_{2,t}}$ (GL's Linear($\Sigma$)) | `gl.py`, `fit_gl_activity` |
| GL 4-factor | GL with two-exponential kernels $K(\ell) = (1-\theta)\lambda_0 e^{-\lambda_0 \ell/252} + \theta\lambda_1 e^{-\lambda_1 \ell/252}$ (GL's 4-factor Markovian model) | `gl.py`, `fit_gl4` |
| ARCH(1000) | $s^2_t = c + \sum_{\ell<1000} a_\ell r^2_{t-\ell}$, $a_\ell \ge 0$ | `arch_models.py`, `fit_arch` |
| ARCH-TSPL | $s^2_t = c + b_2 R_{2,t}$ | `arch_models.py`, `fit_arch_tspl` |
| QARCH | $s^2_t = c + b_1 R_{1,t} + b_2 R_{2,t}$ (diagonal QARCH) | `arch_models.py`, `fit_qarch` |
| ZHawkes | $s^2_t = c + b_2 R_{2,t} + b_z R_{1,t}^2$ | `arch_models.py`, `fit_zhawkes` |
| Quadratic rough Heston | $s^2_t = a (Z_t - b)^2 + c$, $Z$ a Mittag-Leffler moving average of returns | `heston_models.py` |
| Threshold EWMA Heston | $\sigma_t = \underline{\nu} + \beta(\bar m - m_t)_+$, $m_t$ an EWMA of past returns (Parent 2023, thresholded model, $\tau_1, \xi \to 0$) | `heston_models.py` |
| LHAR | HAR plus the 1/5/22-day means of $\min(r, 0)$ (Corsi and Reno 2012) | `har.py` |
| GJR-GARCH, EGARCH, APARCH | Student-t maximum likelihood on all returns before the refit day; the model's expected average variance over the next 21 days (vol index) or $h$ days (realised vol), recalibrated linearly | `garch.py`, `fit_garch` |

$R_1, R_2$ use GL's power-law kernels. **Fitting.** Volatility models (the two GL variants and the threshold EWMA
Heston) exactly like GL direct. Variance models: for the vol index, least squares on the volatility (solved as
reweighted least squares on the variance, so the models stay linear in their coefficients, `kernel_fit.var_fit`); for
realised vol, OLS on $RV(t,h)$, with the same floor and cap as HAR. Nonlinear parameters (kernels, $\alpha, \lambda, b$,
thresholds) by Nelder-Mead from several starts, as for GL. These GARCH models need no extra package (only **GJR
recalibrated** uses `arch`). **Tests:** `tests/test_benchmarks.py`.

## 6.2 Scores

$$\mathrm{QLIKE}(y, F) = \frac{y}{F} - \log\frac{y}{F} - 1 \tag{E23}$$

(zero when $F = y$; robust to noise in the realised-variance proxy; penalises under-prediction more). For the vol index:
MSE in vol-index points. Comparisons use the **Diebold-Mariano** $t$ of the daily loss difference with a
Bartlett/Newey-West variance ($h + 5$ lags for realised vol, 22 for the vol index), because forecast errors on
consecutive days are strongly correlated (overlapping targets). **(E24)** **Code:** `metrics.py`.

## 6.3 Comparison tests (`stat_tests/`)

The runners' reports contain only the Diebold-Mariano test. The fuller set of tests used in the project is in
`stat_tests/` and runs on the saved forecasts (`results/<index>_<task>/forecasts.pkl`), writing a `tests/` folder next
to each file:

```
python stat_tests/run_all_tests.py              # every results file; or name files
python stat_tests/spa.py results/sp500_realised_vol/forecasts.pkl
```

Every test is run for each horizon (or the vol index), each loss and each subset of days: all days, to 2012, 2013 on,
vol index at the forecast $\ge 30$ and $< 15$, and 2020-2022. Losses: QLIKE (headline), MSE and MAE of variance and of
vol for realised vol; MSE (headline) and MAE in points for the vol index. Shared pieces are in `common.py`, including
`EXCLUDE`, models to leave out of every test (none by default; or set the environment variable `EXCLUDE_MODELS`, names
separated by `;`).

| File | Test | Question it answers |
|---|---|---|
| `dm.py` | Diebold-Mariano (E24), all pairs and against each GL | is model A's mean loss different from model B's? |
| `spa.py` | Hansen (2005) SPA, each model as the benchmark | does **any** model beat this one? ($p < 0.05$: yes) |
| `mcs.py` | Hansen-Lunde-Nason model confidence set, $T_R$ and $T_{\max}$ | which models cannot be told apart from the best? |
| `mz.py` | Mincer-Zarnowitz $y = a + bF$; encompassing $y = a + w_1 F_{ELM} + w_2 F_{other}$ | information content ($R^2$), bias ($a=0, b=1$), does ELM add information? |
| `yearly.py` | loss per test year, winner, % vs each GL with in-year DM $t$ | is the gain steady or from a few years? |
| `episodes.py` | high-vol days grouped into episodes, whole episodes resampled | is the high-vol result more than one or two crises? |

**SPA.** With model $b$ as benchmark and $d_{k,t} = L_{b,t} - L_{k,t}$ ($>0$ where model $k$ is better),

$$T = \max\Big(0,\ \max_k \frac{\sqrt n\, \bar d_k}{\hat\omega_k}\Big) \tag{E25}$$

with $\hat\omega_k$ the bootstrap standard deviation of $\sqrt n\,\bar d_k$. The p-value comes from the stationary
bootstrap (random blocks with mean length $\max(10, 2h)$ days for realised vol, 22 for the vol index; 2000 draws),
recentred as in Hansen (2005); the consistent version $\mathrm{SPA}_c$ is reported. A naive forecast (realised variance
of the last $h$ days) is added to the realised-vol comparisons as a floor.

**MCS.** Start from all models; test equal mean loss with $T_R = \max_{i,j} |\bar d_{ij}|/\widehat{\mathrm{sd}}(\bar
d_{ij})$ (or $T_{\max}$, each model against the set average) using the same bootstrap; if rejected, drop the worst model
and repeat. A model's MCS p-value is the running maximum of the elimination p-values; it is in the 90% MCS if
$p \ge 0.10$. **(E26)**

**Mincer-Zarnowitz and encompassing.** OLS with Newey-West standard errors ($h$ lags; 22 for the vol index), in
variance, vol and log-vol space for realised vol. $R^2$ is unchanged by any linear recalibration, so it measures
information only; $(a, b) = (0, 1)$ for an unbiased forecast. **(E27)**

**Episode bootstrap.** Days with the vol index $\ge 20, 30, 40$ are grouped into episodes (a gap of more than 10 trading
days starts a new one); 2000 resamples of whole episodes give a 95% interval for the loss difference between the main
ELM model and each other model, and the share of draws where ELM is better. **(E28)**

# 7. What we found

Reference results: seven markets, test years 2010 to November 2026, the settings of the runners unchanged. Every number
below is in `results/<market>_<task>/report.txt` and `results/<market>_<task>/tests/`.

**Vol index, RMSE in vol-index points** (lower is better):

| | ELM split | Fall only PDV-GL | GL direct |
|---|---|---|---|
| S&P 500 / VIX | 2.56 | 2.55 | 2.71 |
| Dow / VXD | 2.39 | 2.68 | 2.83 |
| Nasdaq-100 / VXN | 2.73 | 2.63 | 2.80 |
| DAX / VDAX | 2.58 | 2.37 | 2.33 |
| Euro Stoxx 50 / VSTOXX | 2.63 | 2.53 | 2.61 |
| Nikkei 225 / Nikkei VI | 3.23 | 3.38 | 3.62 |
| Nifty 50 / India VIX | 2.92 | 2.83 | 3.23 |

ELM split and Fall only PDV-GL are the two best of 18 models on average; against GL direct ELM split is statistically
tied overall (significantly better on the Nikkei, significantly worse on the DAX), and it is significantly better than
the GARCH-, HAR- and Heston-type benchmarks in almost every market.

**Realised vol, average rank of 20 models over the seven markets** (1 = best):

| | QLIKE 1d | QLIKE 1w | QLIKE 1m | sq. error 1d | sq. error 1w | sq. error 1m |
|---|---|---|---|---|---|---|
| ELM split | 4.1 | 3.4 | 7.0 | 1.1 | 1.9 | 2.0 |
| Fall only PDV-GL | 2.1 | 1.6 | 8.0 | 3.1 | 3.0 | 3.6 |
| GL direct | 2.9 | 4.0 | 9.0 | 5.1 | 4.9 | 6.3 |

On the squared error in vol points no model is significantly better than ELM split (SPA) in any market at any horizon.

**What the model learns.** Falls raise volatility roughly in proportion to their size and their effect fades within
weeks; rallies add almost nothing to the vol index and lower the next day's realised volatility. The main weakness: the
fitted values swing too little, so ELM is too high in calm markets (most of all in Europe) and too low at crisis peaks.

# 8. Equation $\to$ code map

| Eq. | What | File | Function (line) |
|---|---|---|---|
| E1 | returns, $s_r$ | `data.py`, `backtest.py` | `load` (10); `_prepare` (128) |
| E2 | rank-1 model | `model.py` | `predict_rank1` (323) |
| E3 | memory units $F_i$ | `model.py` | `Neurons.__init__` (46), `Neurons.F` (56) |
| E4 | response units $G_j$, $z$, $\lvert z\rvert$ | `model.py` | `Neurons.G` (61) |
| E5 | feature tensor $X$ | `model.py` | `features(split=False)` (77); `X_beta`, `X_alpha` (134, 139) |
| E6, E7 | split model, $X^\pm$ | `model.py` | `features(split=True)` (77); `predict_split` (327) |
| E8 | ridge, per-column penalties | `model.py` | `ridge` (147); `g_penalties` (162) |
| E9-E12 | rank-1 fit: relaxed, SVD, ALS | `model.py` | `fit_rank1` (171; steps marked) |
| E13 | split fit | `model.py` | `fit_split` (201) |
| E14-E16 | importance sampling | `model.py` | `importance_neurons` (348) |
| E17 | realised variance target | `data.py` | `realised_variance` (49) |
| E18 | positivity | `model.py` | `pos` (29) |
| E19 | training rows, no look-ahead | `backtest.py` | `_rv_task` (167) |
| E20 | vol $\to$ variance, floor, cap | `backtest.py` | `put` inside `_rv_task` (181) |
| E21 | Guyon-Lekeufack | `gl.py` | `fit_gl` (62) |
| E22 | vol-index task | `backtest.py` | `_vix_task` (339) |
| E23, E24 | QLIKE, Diebold-Mariano | `metrics.py`; `stat_tests/common.py`, `dm.py` | `qlike` (13), `dm_t` (18); `dm_t`, `dm.run` |
| E25 | SPA test | `stat_tests/spa.py`, `common.py` | `spa`; `stationary_indices` |
| E26 | model confidence set | `stat_tests/mcs.py` | `mcs` |
| E27 | Mincer-Zarnowitz, encompassing | `stat_tests/mz.py` | `mz`, `ols_hac` |
| E28 | episode bootstrap | `stat_tests/episodes.py` | `run` |

# 9. Where the fit happens: one refit year, step by step

Realised vol (`backtest._rv_task(j)`), for refit day $R_0$:

1. **Training rows** for each horizon (E19).
2. **GL direct, Fall only PDV-GL**: `gl.fit_gl` per horizon $\to$ `put` (E20).
3. **HAR, log-HAR**: OLS per horizon.
4. **Stage 1 + stage 2**: `model.importance_neurons` with one target per horizon $\to$ 10 neuron sets (E14-E16).
5. For **each neuron set**:
   a. `model.features` $\to X^-, X^+$; $X = X^- + X^+$ (E5, E7).
   b. For $h = 1, 5, 21$ (in this order):
      `fit_rank1` (E9-E12) $\to$ rank-1 forecast;
      `fit_split` from the rank-1 $\beta$ (E13) $\to$ split forecast;
      `fit_late` $\to$ late-combination forecast.
      Each forecast passes through `pos` (E18) and is added to the average over the 10 sets.
6. **Averages $\to$ variance** with `put` (E20).

The vol index (`backtest._vix_task(j)`) is the same with one target (the vol index), no `pos` and no variance step.

Refit years are independent tasks run in parallel (`backtest._run`), one process per year. A year takes a few minutes
on one core for realised vol (3 horizons $\times$ 10 sets); the vol index is faster.

# 10. Running it

```
INDEX=sp500 python run_vol_index.py      # INDEX = a name from data/indices.csv; settings at the top of the file
INDEX=sp500 python run_realised_vol.py
python stat_tests/run_all_tests.py       # DM, SPA, MCS, MZ, year by year, episodes on every results file
python plot.py sp500                     # all figures for one market
python make_interactive.py               # results/interactive_vol_index.html
python tests/test_model.py               # checks on simulated data (about a minute)
python tests/test_benchmarks.py
```

For a quick test set `SEEDS = 1` and `ONLY_YEARS = [2015, 2020]`. Results go to `results/<index>_vol_index/` and
`results/<index>_realised_vol/`: `report.txt`, `forecasts.pkl` (all forecasts and the fitted shapes) and the shape plots.

# 11. Data and adding a market

The price data are not part of the repository. Each market needs a file `data/<csv>` with three columns
`date, price, vol` (daily closes of the price index, and of its volatility index in percentage points, e.g. 18.4; the
vol column may be empty where missing or for a market without a vol index), one row per trading day. Use price indices,
not total-return indices: the models work on daily log returns.

`data/indices.csv` lists the markets. Its columns: `name` (used as `INDEX`), `label`, `csv` (file name), `min_years`
(years of realised-vol targets after the 1000-day burn-in before the first realised-vol test year), `vol_first_test`
(first vol-index test year; `auto` = the later of the year after the burn-in and the fifth full year of vol-index data;
empty = no vol-index task). It lists the seven markets of the reference results.

To add a market: put its file in `data/`, add a row to `data/indices.csv`, and run with the settings unchanged:
```
INDEX=<name> python run_vol_index.py
INDEX=<name> python run_realised_vol.py
INDEX=<name> SEED_OFFSET=1 python run_realised_vol.py      # repeat with different random neurons
```
`SEED_OFFSET=k` draws a completely different set of random neurons; results go to `results/<name>_..._s<k>/`. Offset 0
reproduces the reference results. Every report shows the seed offset and a code fingerprint (`code ...`).

# 12. Open questions worth looking at

* **Calm markets and peaks.** ELM's fitted values swing too little: too high in calm markets (most of all the VDAX
  and VSTOXX), too low at crisis peaks, and too low on the day of a large fall. Is this the ridge shrinkage, the
  baseline level, or a part of the European vol indices that returns do not explain?
* **Identification at 21 days.** The 21-day targets of consecutive days share 20 of their 21 returns, so the split
  fit at 21 days is weakly identified and the $f_-/f_+$ balance moves from year to year. A penalty that shrinks $f_+$
  towards a scaled $f_-$, or fixing $g$ at the 1-day fit, may help.
* **Penalty scale.** $\lambda$ acts on standardised features but an unstandardised target (3.1), so the same $\lambda$
  is stronger for low-vol indices. Standardising $y$ would make penalties comparable across indices.
* **The rank-1 start.** Split always starts from the rank-1 $g$; other starts (e.g. from the relaxed problem of the split
  model) could reach different, possibly better, local optima.
