"""
pdv/data.py - data, targets and the refit calendar.

Input csv: three columns  date, price, vol  (the vol column may be empty where the vol index is missing).
"""
import numpy as np
import pandas as pd


def load(path):
    """Load trading dates, daily log returns, and the volatility index.

    Rows with a missing, non-finite, or non-positive price are excluded before
    returns are calculated. This handles non-trading dates present in the CSV
    and prevents missing prices from propagating NaNs into the return features.
    Missing volatility-index values are preserved as NaN.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if not {"date", "price", "vol"}.issubset(df.columns):
        raise ValueError(
            "Input CSV must contain columns named 'date', 'price', and 'vol'. "
            f"Found: {df.columns.tolist()}"
        )

    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["vol"] = pd.to_numeric(df["vol"], errors="coerce")

    valid_price = np.isfinite(df["price"].to_numpy()) & (df["price"].to_numpy() > 0)
    dropped = int((~valid_price).sum())
    if dropped:
        df = df.loc[valid_price].reset_index(drop=True)
        print(f"data.load: excluded {dropped} rows with missing or invalid prices")

    if len(df) < 2:
        raise ValueError("At least two valid price observations are required to compute returns")

    price = df["price"].to_numpy(dtype=float)
    r = np.concatenate([[0.0], np.diff(np.log(price))])
    vol = df["vol"].to_numpy(dtype=float)

    if not np.all(np.isfinite(r)):
        raise ValueError("Non-finite returns remain after removing invalid price rows")

    return df["date"].to_numpy(), r, vol


def realised_variance(r, h):
    """RV(t, h) = 252/h * sum_{i=1..h} r_{t+i}^2 : annualised variance over the NEXT h days, known at t + h.   [E17]
    NaN for the last h days."""
    T = len(r)
    cs = np.concatenate([[0.0], np.cumsum(r ** 2)])
    rv = np.full(T, np.nan)
    rv[: T - h] = 252 / h * (cs[h + 1:] - cs[1: T - h + 1])[: T - h]
    return rv


def trailing_vol(r, n):
    """annualised realised vol over the LAST n days, up to and including day t (used by the RV -> vol index regression)"""
    T = len(r)
    cs = np.concatenate([[0.0], np.cumsum(r ** 2)])
    out = np.full(T, np.nan)
    t = np.arange(n, T)
    out[t] = np.sqrt(252 / n * (cs[t + 1] - cs[t + 1 - n]))
    return out


def refit_days(dates, first_test_year):
    """index of the first trading day of every January from first_test_year on (the refit days)"""
    yrs = pd.DatetimeIndex(dates).year.to_numpy()
    return [int(np.argmax(yrs >= y)) for y in range(first_test_year, int(yrs[-1]) + 1)]


def registry(path=None):
    """data/indices.csv: one row per market. Columns
      name            short name (also the results folder prefix)
      label           for reports
      csv             file in data/ with columns date, price, vol
      min_years       realised vol: years of targets after the 1000-day burn-in before the first test year
      vol_first_test  vol-index task: first test year; empty = no vol-index task; 'auto' = vol_first_test_auto()"""
    import os
    path = path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "indices.csv")
    df = pd.read_csv(path, dtype=str).fillna("")
    return {r["name"]: r.to_dict() for _, r in df.iterrows()}


def vol_first_test_auto(dates, vix, L=1000, min_vol_years=5):
    """first test year for the vol-index task when not set by hand: the later of (a) the year after the 1000-day burn-in
    of prices and (b) the first full calendar year of vol-index data + min_vol_years (enough vol-index days to fit on)"""
    yrs = pd.DatetimeIndex(dates).year.to_numpy()
    ok = np.isfinite(vix)
    if not ok.any():
        return None
    y_first = int(yrs[ok][0]) + (0 if pd.DatetimeIndex(dates)[ok][0].dayofyear <= 10 else 1)
    return max(int(yrs[L - 1]) + 1, y_first + min_vol_years)
