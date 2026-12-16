import numpy as np
import pandas as pd
import pytest

from backtest import BookResult
from config import DEFAULT
from data import make_demo_data
from main import VARIANTS
from strategies import apply_vol_target, build_strategy, drifting_portfolio, momentum_rotation, tradable_mask


def _reference_drift(targets, returns, cost_bps):
    """Independent implementation tracking dollar holdings instead of weights."""
    cash, hold = 1.0, np.zeros(returns.shape[1])
    values = []
    for d, r in returns.iterrows():
        hold = hold * (1 + r.to_numpy())
        nav = cash + hold.sum()
        if d in targets.index:
            traded = np.abs(targets.loc[d].to_numpy() * nav - hold).sum()
            nav -= traded * cost_bps / 10_000          # pay costs, then size to target
            hold = targets.loc[d].to_numpy() * nav
            cash = nav - hold.sum()
        values.append(cash + hold.sum())
    return pd.Series(values, index=returns.index)


def test_drifting_portfolio_matches_dollar_accounting():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=300)
    returns = pd.DataFrame(rng.normal(0.0005, 0.02, (300, 4)), index=idx, columns=list("ABCD"))
    targets = pd.DataFrame(rng.dirichlet(np.ones(5), 12)[:, :4], index=idx[::25], columns=list("ABCD"))
    port, turnover, _ = drifting_portfolio(targets, returns, cost_bps=10)
    ours = (1 + port).cumprod()
    ref = _reference_drift(targets, returns, 10)
    assert np.allclose(ours.to_numpy(), ref.to_numpy(), rtol=1e-10)
    assert turnover.iloc[0] == pytest.approx(targets.iloc[0].sum())


def test_weights_drift_between_rebalances():
    idx = pd.bdate_range("2020-01-01", periods=3)
    returns = pd.DataFrame({"A": [0.0, 1.0, 0.0], "B": [0.0, 0.0, 0.0]}, index=idx)
    targets = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=idx[:1])
    _, _, gross = drifting_portfolio(targets, returns, 0)
    assert gross.iloc[-1] == pytest.approx(1.0)       # fully invested, no cash appears
    port, _, _ = drifting_portfolio(targets, returns, 0)
    assert port.iloc[1] == pytest.approx(0.5)         # A doubles at 50% weight


def test_nan_target_keeps_drifted_weight():
    idx = pd.bdate_range("2020-01-01", periods=3)
    returns = pd.DataFrame({"A": [0.0, 0.1, 0.0], "B": [0.0, -0.1, 0.0]}, index=idx)
    targets = pd.DataFrame({"A": [0.5, np.nan], "B": [0.5, 0.0]}, index=idx[[0, 1]])
    _, turnover, gross = drifting_portfolio(targets, returns, 0)
    assert turnover.iloc[1] == pytest.approx(0.45)    # only B (drifted to 0.45) is sold
    assert gross.iloc[1] == pytest.approx(0.55)


def _demo(n_days=900, seed=5):
    data = make_demo_data(list(DEFAULT.WATCHLIST[:10]) + ["SPY"], n_days=n_days, seed=seed)
    bench = data.pop("SPY")["Close"]
    return data, bench.iloc[260:], bench


def test_momentum_costs_reduce_returns_monotonically():
    data, bc, full = _demo()
    finals = []
    for c in (0, 10, 50):
        book = momentum_rotation(data, bc, full, DEFAULT.replace(COST_BPS=c))
        finals.append(book.equity.iloc[-1])
        assert (book.gross <= 1 + 1e-9).all()
    assert finals[0] > finals[1] > finals[2]


def test_momentum_sells_a_name_the_day_after_it_leaves_the_universe():
    data, bc, full = _demo()
    base = momentum_rotation(data, bc, full, DEFAULT)
    held_name = base.holdings.holdings.iloc[0].split(", ")[0]
    trade_day = base.turnover[base.turnover > 0].index[0]
    leave = bc.index[bc.index.get_loc(trade_day) + 10]
    member = pd.DataFrame(True, index=bc.index, columns=list(data))
    member.loc[leave:, held_name] = False
    book = momentum_rotation(data, bc, full, DEFAULT, member)
    sell_day = bc.index[bc.index.get_loc(leave) + 1]
    pd.testing.assert_series_equal(book.equity.loc[:leave], base.equity.loc[:leave])
    assert book.turnover.loc[sell_day] > 0                      # forced sale at t+1's close
    assert book.gross.loc[sell_day] < base.gross.loc[sell_day] - 0.1


def test_momentum_exits_a_name_whose_data_ends():
    data, bc, full = _demo()
    base = momentum_rotation(data, bc, full, DEFAULT)
    name = base.holdings.holdings.iloc[0].split(", ")[0]
    trade_day = base.turnover[base.turnover > 0].index[0]
    end = bc.index[bc.index.get_loc(trade_day) + 5]
    cut = {**data, name: data[name].loc[:end]}
    book = momentum_rotation(cut, bc, full, DEFAULT)
    assert book.turnover.loc[end:].iloc[1:3].sum() > 0          # sold within two days of the last bar
    later = book.holdings[book.holdings["index"] > end].holdings
    assert not later.str.contains(name).any()                   # never bought again


def test_tradable_mask_spans_first_to_last_bar():
    idx = pd.bdate_range("2020-01-01", periods=6)
    closes = pd.DataFrame({"A": [np.nan, 1, np.nan, 1, np.nan, np.nan]}, index=idx)
    assert tradable_mask(closes, None)["A"].tolist() == [False, True, True, True, False, False]


def _book(r, gross):
    eq = 100 * (1 + r).cumprod()
    return BookResult(equity=eq, gross=pd.Series(gross, index=r.index))


def test_vol_target_hits_its_target_on_a_half_invested_book():
    idx = pd.bdate_range("2015-01-01", periods=3000)
    q = np.random.default_rng(1).normal(0, 0.02, 3000)          # 32% vol per unit of exposure
    book = _book(pd.Series(0.5 * q, index=idx), 0.5)           # half cash: book vol ~16%
    cfg = DEFAULT.replace(VOL_TARGET=0.10, MAX_LEVERAGE=5.0, COST_BPS=0, BORROW_RATE=0.0)
    scaled = apply_vol_target(book, cfg).equity.pct_change().iloc[100:]
    assert scaled.std() * np.sqrt(252) == pytest.approx(0.10, rel=0.05)


def test_vol_target_respects_leverage_cap():
    idx = pd.bdate_range("2020-01-01", periods=400)
    r = pd.Series(np.random.default_rng(1).normal(0, 0.001, 400), index=idx)  # ~1.6% vol
    cfg = DEFAULT.replace(VOL_TARGET=0.15, MAX_LEVERAGE=1.5, COST_BPS=0, BORROW_RATE=0.0)
    out = apply_vol_target(_book(r, 0.5), cfg)
    assert out.gross.max() <= 1.5 + 1e-9


def test_vol_target_does_not_recharge_the_books_own_trades():
    idx = pd.bdate_range("2020-01-01", periods=300)
    r = pd.Series(np.random.default_rng(2).normal(0, 0.01, 300), index=idx)
    gross = np.where(np.arange(300) % 2, 0.4, 0.8)               # the book trades every day
    cfg = DEFAULT.replace(VOL_TARGET=1e6, MAX_LEVERAGE=1.0, BORROW_RATE=0.0)  # L pinned at 1.0
    free = apply_vol_target(_book(r, gross), cfg.replace(COST_BPS=0)).equity
    paid = apply_vol_target(_book(r, gross), cfg.replace(COST_BPS=10)).equity
    pd.testing.assert_series_equal(free, paid)                  # constant L: the overlay never trades


def test_vol_target_no_trade_band_limits_overlay_turnover():
    idx = pd.bdate_range("2015-01-01", periods=1500)
    q = pd.Series(np.random.default_rng(3).normal(0, 0.015, 1500), index=idx)
    cfg = DEFAULT.replace(VOL_TARGET=0.10, MAX_LEVERAGE=5.0)
    banded = apply_vol_target(_book(0.6 * q, 0.6), cfg).leverage
    free = apply_vol_target(_book(0.6 * q, 0.6), cfg.replace(VOL_BAND=0.0)).leverage
    assert (banded.diff().abs() > 0).sum() < 0.2 * (free.diff().abs() > 0).sum()


def test_vol_target_gross_cap_holds_on_the_breakout_book():
    # The breakout book buys at the open, after the overlay has set L from yesterday's gross.
    data, bc, full = _demo(n_days=1500, seed=4)
    book = build_strategy(data, bc, full, DEFAULT.replace(VOL_TARGET=0.30, MAX_LEVERAGE=1.5))
    assert book.gross.max() <= 1.5 + 1e-9
    assert book.leverage.max() > 1.2                             # the cap actually binds somewhere


def test_momentum_missing_bar_through_the_engine():
    data, bc, full = _demo()
    base = momentum_rotation(data, bc, full, DEFAULT)
    name = base.holdings.holdings.iloc[0].split(", ")[0]
    trade_days = base.turnover[base.turnover > 0].index
    gap_day = bc.index[bc.index.get_loc(trade_days[0]) + 7]     # mid-month: no rebalance that day
    holed = {**data, name: data[name].drop(gap_day)}
    book = momentum_rotation(holed, bc, full, DEFAULT)
    after = bc.index[bc.index.get_loc(gap_day) + 1]
    assert book.equity.loc[gap_day] != base.equity.loc[gap_day]  # the day's move is not seen...
    assert book.equity.loc[after] == pytest.approx(base.equity.loc[after], rel=1e-12)  # ...until the next bar


def test_momentum_trade_on_a_missing_bar_moves_to_the_next_bar():
    data, bc, full = _demo()
    base = momentum_rotation(data, bc, full, DEFAULT)
    rebal = base.turnover[base.turnover > 0].index[3]
    nxt = bc.index[bc.index.get_loc(rebal) + 1]
    holed = {t: df.drop(rebal) for t, df in data.items()}       # no stock trades that day
    book = momentum_rotation(holed, bc, full, DEFAULT)
    assert base.turnover.loc[rebal] > 0 and book.turnover.loc[rebal] == 0
    assert book.turnover.loc[nxt] > 0                           # done on the next bar instead
    later = bc.index[bc.index.get_loc(rebal) + 5]
    assert book.gross.loc[later] == pytest.approx(base.gross.loc[later], abs=0.02)


def test_momentum_trades_in_its_first_month_when_the_regime_allows():
    # Regression: indicators were computed on prices cut to the window, so the
    # book could not trade for its first ~250 days.
    data, bc, full = _demo()
    regime_on = (full > full.rolling(DEFAULT.SLOW_MA).mean()).reindex(bc.index)
    first_on = regime_on[regime_on].index[0]
    book = momentum_rotation(data, bc, full, DEFAULT)
    first_trade = book.turnover[book.turnover > 0].index[0]
    assert (first_trade - max(first_on, bc.index[0])).days <= 35


@pytest.mark.parametrize("name", list(VARIANTS))
def test_every_variant_is_unchanged_by_future_data(name):
    data, _, full = _demo(n_days=1100, seed=8)
    cfg = DEFAULT.replace(**VARIANTS[name])
    cut_at = full.index[900]

    def run(end):
        d = {t: df.loc[:end] for t, df in data.items()}
        f = full.loc[:end]
        return build_strategy(d, f.iloc[260:], f, cfg).equity

    short, long = run(cut_at), run(full.index[-1])
    # Stop before the last month: the short run's final partial month is a rebalance date for the core blend.
    stop = short.index[-25]
    pd.testing.assert_series_equal(short.loc[:stop], long.loc[:stop])


def test_one_missing_bar_does_not_lock_a_name_out_of_momentum():
    data, bc, full = _demo()
    base = momentum_rotation(data, bc, full, DEFAULT)
    name = base.holdings.holdings.iloc[5].split(", ")[0]
    day = base.holdings["index"].iloc[5]
    gap = bc.index[bc.index.get_loc(day) - 30]                  # a month before that decision
    holed = momentum_rotation({**data, name: data[name].drop(gap)}, bc, full, DEFAULT)
    assert holed.holdings.holdings.iloc[5] == base.holdings.holdings.iloc[5]


def test_momentum_never_buys_a_name_after_its_last_bar():
    data, bc, full = _demo()
    base = momentum_rotation(data, bc, full, DEFAULT)
    day = base.holdings["index"].iloc[4]                        # a month-end decision date
    name = base.holdings.holdings.iloc[4].split(", ")[0]
    assert name not in base.holdings.holdings.iloc[3].split(", ")   # a new buy on this date
    cut = momentum_rotation({**data, name: data[name].loc[:day]}, bc, full, DEFAULT)
    nxt = bc.index[bc.index.get_loc(day) + 1]
    assert cut.turnover.loc[nxt] < base.turnover.loc[nxt]       # the buy at a stale price is skipped


def test_vol_target_hits_target_on_a_book_with_changing_gross():
    idx = pd.bdate_range("2012-01-01", periods=3000)
    rng = np.random.default_rng(7)
    gross = pd.Series(np.repeat(rng.uniform(0.3, 1.0, 60), 50), index=idx)   # exposure regimes
    r = gross * rng.normal(0, 0.012, 3000)                        # book vol 6-19%
    cfg = DEFAULT.replace(VOL_TARGET=0.10, MAX_LEVERAGE=5.0, COST_BPS=0, BORROW_RATE=0.0, VOL_BAND=0.0)
    out = apply_vol_target(_book(r, gross.to_numpy()), cfg).equity.pct_change().iloc[100:]
    assert out.std() * np.sqrt(252) == pytest.approx(0.10, rel=0.1)
