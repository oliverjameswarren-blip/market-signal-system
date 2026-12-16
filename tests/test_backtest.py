"""The engine must not use future prices: truncating the data cannot change the past."""
import numpy as np
import pandas as pd
import pytest

from backtest import performance, run_backtest, trades_in_window
from config import DEFAULT
from data import make_demo_data

TICKERS = ["A", "B", "C", "D", "E", "F"]


def _run(n_days):
    data = make_demo_data(TICKERS + ["SPY"], n_days=900, seed=7)
    data = {t: df.iloc[:n_days] for t, df in data.items()}
    bench = data.pop("SPY")["Close"]
    return run_backtest(data, bench.iloc[260:], DEFAULT)


def test_equity_curve_unchanged_by_future_data():
    short, full = _run(700), _run(900)
    # The last bar of the short run liquidates open positions ("data ended"); compare before it.
    end = short.equity.index[-2]
    pd.testing.assert_series_equal(short.equity.loc[:end], full.equity.loc[:end])


def test_no_trades_means_flat_equity():
    data = make_demo_data(TICKERS + ["SPY"], n_days=400, seed=3)
    bench = data.pop("SPY")["Close"]
    for df in data.values():          # a falling market never triggers a breakout entry
        for col in ("Open", "High", "Low", "Close"):
            df[col] = np.linspace(200, 100, len(df))
    res = run_backtest(data, bench.iloc[260:], DEFAULT)
    assert res.trades.empty
    assert res.equity.nunique() == 1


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
    trades = run_backtest(data, bench.iloc[260:], DEFAULT).trades
    assert not trades.empty
    t0 = trades.iloc[0]
    df = data["X"].copy()
    d = df.index.get_loc(t0.entry_date) + 5
    df.iloc[d, df.columns.get_loc("Open")] = df["Close"].iloc[d - 1] * 0.7   # 30% gap down
    df.iloc[d, df.columns.get_loc("Low")] = df["Open"].iloc[d]
    trades2 = run_backtest({"X": df}, bench.iloc[260:], DEFAULT).trades
    stop_trade = trades2[trades2.exit_date == df.index[d]].iloc[0]
    assert stop_trade.reason == "stop" and stop_trade.exit == pytest.approx(df["Open"].iloc[d])


def test_position_is_sold_at_last_close_when_data_ends():
    data, bench = _single_stock()
    full = run_backtest(data, bench.iloc[260:], DEFAULT)
    open_on = full.trades.entry_date.iloc[0] + pd.Timedelta(days=10)
    cut = data["X"].loc[:open_on]                      # "delisted" while the position is open
    res = run_backtest({"X": cut}, bench.iloc[260:], DEFAULT)
    last = res.trades.iloc[-1]
    assert last.reason == "data ended" and last.exit_date == cut.index[-1]
    assert last.exit == pytest.approx(cut["Close"].iloc[-1])
    assert (res.gross.loc[cut.index[-1]:] == 0).all()   # capital is released, not stranded
    assert res.equity.loc[cut.index[-1]:].nunique() == 1


def test_higher_costs_never_help():
    data = make_demo_data(TICKERS + ["SPY"], n_days=900, seed=11)
    bench = data.pop("SPY")["Close"].iloc[260:]
    finals = [run_backtest(data, bench, DEFAULT.replace(COST_BPS=c)).equity.iloc[-1] for c in (0, 10, 40)]
    assert finals[0] >= finals[1] >= finals[2]


def test_cash_never_negative_and_position_cap_holds():
    data = make_demo_data(TICKERS + ["SPY"], n_days=900, seed=12)
    bench = data.pop("SPY")["Close"].iloc[260:]
    res = run_backtest(data, bench, DEFAULT)
    assert (res.gross <= 1 + 1e-9).all() and (res.gross >= 0).all()
    assert len(res.trades) > 0


def test_trade_window_excludes_trades_that_straddle_the_boundary():
    d = pd.Timestamp
    trades = pd.DataFrame({"entry_date": [d("2021-06-01"), d("2021-12-01"), d("2013-12-01")],
                           "exit_date": [d("2021-07-01"), d("2022-02-01"), d("2014-02-01")]})
    kept = trades_in_window(trades, "2014-01-01", "2021-12-31")
    assert len(kept) == 1 and kept.entry_date.iloc[0] == d("2021-06-01")
