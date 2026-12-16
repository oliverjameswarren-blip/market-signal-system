"""
Price data: daily adjusted OHLCV from Yahoo Finance, or simulated OHLCV for
offline tests and the random-walk null test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def download_prices(tickers: list[str], start: str, end: str | None = None) -> dict[str, pd.DataFrame]:
    """Daily OHLCV (split and dividend adjusted) for each ticker."""
    import yfinance as yf  # imported lazily so offline runs don't need it

    data = {}
    for t in tickers:
        try:
            df = yf.Ticker(t).history(start=start, end=end, auto_adjust=True)
        except Exception as e:
            print(f"  ! could not download {t}: {e}")
            continue
        if df is None or len(df) < 260:
            print(f"  ! not enough history for {t}, skipping")
            continue
        if pd.Timestamp(df.index[0]).tz_localize(None) > pd.Timestamp(start) + pd.Timedelta(days=30):
            print(f"  i {t} only has data from {df.index[0].date()} (listed later)")
        df.index = pd.to_datetime(df.index).tz_localize(None)
        data[t] = df[COLUMNS].dropna()
    return data


def simulate_ohlc(
    n_days: int,
    daily_vol: float,
    rng: np.random.Generator,
    drift: float = 0.0,
    overnight_share: float = 0.25,
    intraday_steps: int = 32,
    start: str = "2010-01-01",
) -> pd.DataFrame:
    """Geometric random walk with internally consistent OHLC bars.

    Each day's variance is split between an overnight gap (prev close -> open)
    and an intraday path (open -> close) simulated in `intraday_steps` steps;
    High and Low are the extremes of that path. So the open never contains the
    day's move, and a stop is only hit if the simulated price actually trades there.

    `drift` is the expected simple daily return. Log increments have mean
    log(1 + drift) - sigma^2 / 2 so that E[P_t / P_{t-1}] = 1 + drift exactly;
    exponentiating zero-mean log increments would add ~sigma^2/2 a day.
    """
    var_on = overnight_share * daily_vol**2
    var_step = (1 - overnight_share) * daily_vol**2 / intraday_steps
    mu = np.log1p(drift)

    gap = rng.normal(mu * overnight_share - var_on / 2, np.sqrt(var_on), n_days)
    steps = rng.normal(
        mu * (1 - overnight_share) / intraday_steps - var_step / 2, np.sqrt(var_step), (n_days, intraday_steps)
    )
    path = np.cumsum(steps, axis=1)                          # log price relative to the open
    log_open = np.cumsum(gap + np.r_[0.0, path[:-1, -1]])    # open_t = close_{t-1} * gap_t
    log_close = log_open + path[:, -1]
    log_high = log_open + np.maximum(path.max(axis=1), 0.0)
    log_low = log_open + np.minimum(path.min(axis=1), 0.0)

    base = np.log(100.0)
    return pd.DataFrame(
        {
            "Open": np.exp(base + log_open),
            "High": np.exp(base + log_high),
            "Low": np.exp(base + log_low),
            "Close": np.exp(base + log_close),
            "Volume": rng.lognormal(15, 0.4, n_days),
        },
        index=pd.bdate_range(start, periods=n_days),
    )


def make_demo_data(tickers: list[str], n_days: int = 2500, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Simulated prices with a small random drift, for exercising the code offline.
    Not a null: drift is positive on average (about 10% a year)."""
    rng = np.random.default_rng(seed)
    out = {}
    for t in tickers:
        drift = rng.normal(0.0004, 0.0003)
        vol = rng.uniform(0.012, 0.03)
        out[t] = simulate_ohlc(n_days, vol, rng, drift=drift, start="2016-01-01")
    return out
