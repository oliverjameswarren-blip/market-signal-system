"""Simulated OHLC used by the null test."""
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from config import DEFAULT
from data import simulate_ohlc
from random_walk_test import peek, run, zero_drift_data


def test_zero_drift_prices_have_zero_expected_return():
    data = zero_drift_data([f"S{i}" for i in range(40)], seed=11)
    gross = np.concatenate([(df["Close"] / df["Close"].shift(1)).dropna().to_numpy() for df in data.values()])
    se = gross.std() / np.sqrt(len(gross))
    assert abs(gross.mean() - 1) < 4 * se


def test_naive_log_walk_would_drift_up():
    # exp of zero-mean normal increments has mean exp(sigma^2/2) > 1: the bug the simulator avoids
    rng = np.random.default_rng(0)
    vol = 0.03
    assert np.exp(rng.normal(0, vol, 400_000)).mean() - 1 > 0.5 * vol**2 / 2


@settings(max_examples=25, deadline=None)
@given(vol=st.floats(0.005, 0.05), seed=st.integers(0, 10_000), drift=st.floats(-0.001, 0.001))
def test_bars_are_internally_consistent(vol, seed, drift):
    df = simulate_ohlc(300, vol, np.random.default_rng(seed), drift=drift)
    assert (df.Low <= df[["Open", "Close"]].min(axis=1) + 1e-12).all()
    assert (df.High >= df[["Open", "Close"]].max(axis=1) - 1e-12).all()
    assert (df.Low > 0).all()


def test_open_does_not_contain_the_days_move():
    # Overnight gap and intraday move are independent, so corr(open-to-close, gap) ~ 0.
    df = simulate_ohlc(20_000, 0.02, np.random.default_rng(3))
    gap = np.log(df.Open / df.Close.shift(1)).dropna()
    intraday = np.log(df.Close / df.Open).iloc[1:]
    assert abs(np.corrcoef(gap, intraday)[0, 1]) < 0.03


def test_null_test_detects_a_planted_look_ahead():
    # Fast version of the positive control in random_walk_test.py (8 seeds instead of 100).
    base = DEFAULT.replace(COST_BPS=0)
    with peek(5):
        leak = [run(s, base)["Sharpe"] for s in range(1, 9)]
    honest = [run(s, base)["Sharpe"] for s in range(1, 9)]
    t_leak = np.mean(leak) / (np.std(leak, ddof=1) / np.sqrt(8))
    t_honest = np.mean(honest) / (np.std(honest, ddof=1) / np.sqrt(8))
    assert t_leak > 10 and abs(t_honest) < 3


def test_peek_leaves_the_real_code_untouched_afterwards():
    import backtest
    import strategies
    before = (backtest.add_indicators, strategies.momentum_inputs)
    with peek(3):
        assert backtest.add_indicators is not before[0]
    assert (backtest.add_indicators, strategies.momentum_inputs) == before
