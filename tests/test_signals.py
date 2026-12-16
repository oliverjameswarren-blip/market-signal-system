"""Indicators must use only data up to day t (no look-ahead)."""
import pandas as pd

from config import DEFAULT
from data import make_demo_data
from signals import add_indicators

COLS = ["sma_fast", "sma_slow", "breakout_level", "atr", "rsi", "momentum", "volume_ratio", "entry_signal"]


def test_indicators_ignore_future_data():
    df = make_demo_data(["X"], n_days=600, seed=1)["X"]
    full = add_indicators(df, DEFAULT)
    for cut in (300, 450, 599):
        part = add_indicators(df.iloc[:cut], DEFAULT)
        pd.testing.assert_frame_equal(part[COLS], full[COLS].iloc[:cut], check_dtype=False)


def test_breakout_level_excludes_today():
    df = make_demo_data(["X"], n_days=300, seed=2)["X"]
    ind = add_indicators(df, DEFAULT, breakout_days=10)
    t = 200
    assert ind["breakout_level"].iloc[t] == df["High"].iloc[t - 10:t].max()


def test_peek_injection_shifts_the_signal():
    df = make_demo_data(["X"], n_days=600, seed=1)["X"]
    honest = add_indicators(df, DEFAULT)["entry_signal"]
    leaky = add_indicators(df, DEFAULT.replace(PEEK_DAYS=1))["entry_signal"]
    assert leaky.iloc[:-1].tolist() == honest.iloc[1:].tolist()
