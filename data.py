"""
Getting price data: real data from Yahoo Finance, or fake demo data
so you can test the code without an internet connection.
"""
import numpy as np
import pandas as pd

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def download_prices(tickers, start, end=None):
    """Download daily OHLCV data (split/dividend adjusted) for each ticker."""
    import yfinance as yf  # imported here so --demo mode works without it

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


def make_demo_data(tickers, n_days=2500, seed=42):
    """Random-walk prices with OHLC structure. Only for testing the plumbing,
    the results mean nothing financially."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-01", periods=n_days)
    data = {}
    for t in tickers:
        drift = rng.normal(0.0004, 0.0003)
        vol = rng.uniform(0.012, 0.03)
        rets = rng.normal(drift, vol, n_days)
        close = 100 * np.exp(np.cumsum(rets))
        open_ = close * np.exp(rng.normal(0, vol / 3, n_days))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, vol / 2, n_days)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, vol / 2, n_days)))
        volume = rng.lognormal(15, 0.4, n_days)
        data[t] = pd.DataFrame(
            {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
            index=dates,
        )
    return data
