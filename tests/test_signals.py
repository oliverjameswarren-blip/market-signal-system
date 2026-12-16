"""Indicators must use only data up to day t (no look-ahead)."""
import numpy as np
import pandas as pd

from data import make_demo_data
from signals import add_indicators

COLS = ["sma_fast", "sma_slow", "breakout_level", "atr", "rsi", "momentum", "volume_ratio", "entry_signal"]


def test_indicators_ignore_future_data():
    df = make_demo_data(["X"], n_days=600, seed=1)["X"]
    full = add_indicators(df)
    for cut in (300, 450, 599):
        part = add_indicators(df.iloc[:cut])
        pd.testing.assert_frame_equal(part[COLS], full[COLS].iloc[:cut], check_dtype=False)


def test_breakout_level_excludes_today():
    df = make_demo_data(["X"], n_days=300, seed=2)["X"]
    ind = add_indicators(df, breakout_days=10)
    t = 200
    assert ind["breakout_level"].iloc[t] == df["High"].iloc[t - 10:t].max()
