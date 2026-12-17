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
    end = short.equity.index[-1]
    pd.testing.assert_series_equal(short.equity, full.equity.loc[:end])
    pd.testing.assert_series_equal(short.gross, full.gross.loc[:end])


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


def test_position_is_written_off_after_the_delisting_grace_period():
    data, bench = _single_stock()
    bc = bench.iloc[260:]
    full = run_backtest(data, bc, DEFAULT)
    open_on = full.trades.entry_date.iloc[0] + pd.Timedelta(days=10)
    cut = data["X"].loc[:open_on]                      # data stops while the position is open
    res = run_backtest({"X": cut}, bc, DEFAULT)
    last = res.trades.iloc[-1]
    gone = bc.index[bc.index.get_loc(cut.index[-1]) + DEFAULT.DELIST_GRACE]
    assert last.reason == "delisted" and last.exit_date == gone
    assert last.exit == pytest.approx(cut["Close"].iloc[-1] * (1 + DEFAULT.DELIST_RETURN))
    assert (res.gross.loc[gone:] == 0).all()             # capital is released, not stranded
    pd.testing.assert_series_equal(res.equity.loc[:cut.index[-1]], full.equity.loc[:cut.index[-1]])


def test_a_short_halt_is_not_a_delisting():
    data, bench = _single_stock()
    bc = bench.iloc[260:]
    full = run_backtest(data, bc, DEFAULT)
    t0 = full.trades.iloc[0]
    k = data["X"].index.get_loc(t0.entry_date)
    halted = data["X"].drop(data["X"].index[k + 2:k + 2 + DEFAULT.DELIST_GRACE - 1])   # 4 missing bars
    res = run_backtest({"X": halted}, bc, DEFAULT)
    assert "delisted" not in set(res.trades.reason)


def test_single_trade_pnl_by_hand():
    data, bench = _single_stock()
    cfg = DEFAULT.replace(COST_BPS=25)
    t = run_backtest(data, bench.iloc[260:], cfg).trades.iloc[0]
    df = data["X"]
    assert t.entry == df.Open.loc[t.entry_date]                 # filled at the open
    assert t.entry_date > df.index[260]                         # the day after a signal
    c = 25 / 10_000
    shares = round(t.pnl / (t.exit * (1 - c) - t.entry * (1 + c)))
    assert shares > 0
    assert t.pnl == pytest.approx(shares * (t.exit * (1 - c) - t.entry * (1 + c)))
    risk_per_share = t.entry - (t.entry - cfg.STOP_ATR * _atr(df).shift(1).loc[t.entry_date])
    assert t.R == pytest.approx(t.pnl / (shares * risk_per_share))


def _atr(df):
    from signals import add_indicators
    return add_indicators(df, DEFAULT)["atr"]


def test_name_leaving_the_universe_is_sold_at_the_next_open():
    data, bench = _single_stock()
    bc = bench.iloc[260:]
    t0 = run_backtest(data, bc, DEFAULT).trades.iloc[0]
    leave = data["X"].index[data["X"].index.get_loc(t0.entry_date) + 3]
    member = pd.DataFrame({"X": True}, index=bc.index)
    member.loc[leave:, "X"] = False
    t = run_backtest(data, bc, DEFAULT, member=member).trades.iloc[0]
    nxt = bc.index[bc.index.get_loc(leave) + 1]
    assert t.reason == "left universe" and t.exit_date == nxt and t.exit == data["X"].Open.loc[nxt]


def test_market_filter_blocks_new_entries_but_not_exits():
    data, bench = _single_stock()
    bc = bench.iloc[260:]
    off = pd.Series(False, index=bc.index)
    assert run_backtest(data, bc, DEFAULT, market_ok=off).trades.empty
    base = run_backtest(data, bc, DEFAULT).trades.iloc[0]
    switch = data["X"].index[data["X"].index.get_loc(base.entry_date) + 2]
    ok = pd.Series(bc.index < switch, index=bc.index)
    res = run_backtest(data, bc, DEFAULT, market_ok=ok).trades
    assert res.iloc[0].exit_date == base.exit_date              # an open position still exits normally
    assert (res.entry_date < switch).all()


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


def test_entries_are_sized_down_to_the_cash_left():
    data = make_demo_data(TICKERS + ["SPY"], n_days=900, seed=12)
    bench = data.pop("SPY")["Close"].iloc[260:]
    cfg = DEFAULT.replace(MAX_POSITION_PCT=0.5, RISK_PER_TRADE=0.2, MAX_POSITIONS=4)   # caps sum to 200%
    res = run_backtest(data, bench, cfg)
    assert (res.gross <= 1 + 1e-9).all()
    assert res.gross.max() > 0.97                                # the last entry used what was left


def test_price_snapshot_round_trips(tmp_path):
    from data import load_snapshot, save_snapshot
    data = make_demo_data(["A", "B"], n_days=300, seed=1)
    save_snapshot(data, tmp_path / "p.csv.gz")
    back = load_snapshot(tmp_path / "p.csv.gz")
    for t in data:
        pd.testing.assert_frame_equal(back[t], data[t], check_freq=False, rtol=1e-7)


def test_no_entry_below_the_minimum_position_size():
    data = make_demo_data(TICKERS + ["SPY"], n_days=900, seed=12)
    bench = data.pop("SPY")["Close"].iloc[260:]
    res = run_backtest(data, bench, DEFAULT.replace(MIN_POSITION_PCT=0.10))
    sizes = res.trades.assign(value=lambda t: (t.pnl / (t.exit * (1 - 1e-3) - t.entry * (1 + 1e-3))).abs()
                              * t.entry)
    assert len(res.trades) > 0
    assert (sizes.value >= 0.10 * DEFAULT.INITIAL_CAPITAL * 0.5).all()   # equity never halves in this run
