"""The engine must not use future prices: truncating the data cannot change the past."""
import numpy as np
import pandas as pd

from backtest import performance, run_backtest
from data import make_demo_data

TICKERS = ["A", "B", "C", "D", "E", "F"]


def _run(n_days):
    data = make_demo_data(TICKERS + ["SPY"], n_days=900, seed=7)
    data = {t: df.iloc[:n_days] for t, df in data.items()}
    bench = data.pop("SPY")["Close"]
    return run_backtest(data, bench.iloc[260:])


def test_equity_curve_unchanged_by_future_data():
    short, _ = _run(700)
    full, _ = _run(900)
    pd.testing.assert_series_equal(short, full.loc[short.index])


def test_no_trades_means_flat_equity():
    data = make_demo_data(TICKERS + ["SPY"], n_days=400, seed=3)
    bench = data.pop("SPY")["Close"]
    for df in data.values():          # a falling market never triggers a breakout entry
        for col in ("Open", "High", "Low", "Close"):
            df[col] = np.linspace(200, 100, len(df))
    equity, trades = run_backtest(data, bench.iloc[260:])
    assert trades.empty
    assert equity.nunique() == 1


def test_performance_metrics_on_known_series():
    idx = pd.bdate_range("2020-01-01", periods=253)
    equity = pd.Series(100 * 1.001 ** np.arange(253), index=idx)
    m = performance(equity, equity)
    assert abs(m["CAGR"] - (1.001 ** 252 - 1)) < 1e-9
    assert abs(m["Beta vs SPY"] - 1) < 1e-9
    assert m["Max drawdown"] == 0
