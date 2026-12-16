"""The engine must not use future prices: truncating the data cannot change the past."""
import numpy as np
import pandas as pd
import pytest

from backtest import performance, run_backtest
from data import make_demo_data
from strategies import settings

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


def _single_stock(n=420, seed=9):
    """One trending stock plus SPY, so the breakout rule fires."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.01, n)))
    df = pd.DataFrame({"Open": close, "High": close * 1.005, "Low": close * 0.995, "Close": close,
                       "Volume": 1e6}, index=idx)
    return {"X": df}, pd.Series(close, index=idx)


def test_gap_through_stop_fills_at_open():
    data, bench = _single_stock()
    equity, trades = run_backtest(data, bench.iloc[260:])
    assert not trades.empty
    t0 = trades.iloc[0]
    df = data["X"].copy()
    d = df.index.get_loc(t0.entry_date) + 5
    df.iloc[d, df.columns.get_loc("Open")] = df["Close"].iloc[d - 1] * 0.7   # 30% gap down
    df.iloc[d, df.columns.get_loc("Low")] = df["Open"].iloc[d]
    _, trades2 = run_backtest({"X": df}, bench.iloc[260:])
    stop_trade = trades2[trades2.exit_date == df.index[d]].iloc[0]
    assert stop_trade.reason == "stop" and stop_trade.exit == pytest.approx(df["Open"].iloc[d])


def test_no_trading_after_data_ends():
    data, bench = _single_stock()
    cut = data["X"].iloc[:350]                         # "delisted" on day 350
    equity, trades = run_backtest({"X": cut}, bench.iloc[260:])
    last = cut.index[-1]
    assert trades.empty or (trades.exit_date <= last).all()
    assert equity.loc[last:].nunique() == 1           # frozen at the last mark, no stale fills


def test_higher_costs_never_help():
    data = make_demo_data(TICKERS + ["SPY"], n_days=900, seed=11)
    bench = data.pop("SPY")["Close"].iloc[260:]
    finals = []
    for c in (0, 10, 40):
        with settings(COST_BPS=c):
            finals.append(run_backtest(data, bench)[0].iloc[-1])
    assert finals[0] >= finals[1] >= finals[2]


def test_cash_never_negative_and_position_cap_holds():
    data = make_demo_data(TICKERS + ["SPY"], n_days=900, seed=12)
    bench = data.pop("SPY")["Close"].iloc[260:]
    equity, trades = run_backtest(data, bench)
    gross = equity.attrs["gross_exposure"]
    assert (gross <= 1 + 1e-9).all() and (gross >= 0).all()
