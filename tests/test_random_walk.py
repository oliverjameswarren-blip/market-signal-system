"""Simulated OHLC used by the null test."""
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from data import simulate_ohlc
from random_walk_test import zero_drift_data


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
