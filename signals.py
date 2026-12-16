"""
Indicators and the breakout entry signal. Every value on day t uses data up to
and including day t only (tests/test_signals.py checks this by truncation).
"""
from __future__ import annotations

import pandas as pd

from config import Config


def add_indicators(df: pd.DataFrame, cfg: Config, breakout_days: int | None = None) -> pd.DataFrame:
    breakout_days = breakout_days or cfg.BREAKOUT_DAYS
    df = df.copy()
    c = df["Close"]

    df["sma_fast"] = c.rolling(cfg.FAST_MA).mean()
    df["sma_slow"] = c.rolling(cfg.SLOW_MA).mean()

    # Highest high of the previous N days (excludes today)
    df["breakout_level"] = df["High"].rolling(breakout_days).max().shift(1)

    # 14-day ATR (simple average of true range)
    prev_close = c.shift(1)
    true_range = pd.concat(
        [df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["atr"] = true_range.rolling(14).mean()

    # 14-day RSI, Wilder smoothing
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + gain / loss)

    # 12-1 momentum (Jegadeesh & Titman 1993): skip the latest month to avoid short-term reversal
    df["momentum"] = c.shift(21) / c.shift(252) - 1

    # Volume relative to its 20-day average (scan output only)
    df["volume_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()

    df["entry_signal"] = (
        (c > df["sma_slow"])
        & (df["sma_fast"] > df["sma_slow"])
        & (c > df["breakout_level"])
        & (df["rsi"] < cfg.RSI_MAX)
        & (df["momentum"] > 0)
    )
    if cfg.PEEK_DAYS:  # fault injection (positive control only): signal sees the future
        df["entry_signal"] = df["entry_signal"].shift(-cfg.PEEK_DAYS, fill_value=False)
    return df


def score_latest(row: pd.Series) -> int:
    """0-5 count of trend conditions met, used to sort the live scan."""
    score = 0
    score += row["Close"] > row["sma_slow"]
    score += row["sma_fast"] > row["sma_slow"]
    score += row["Close"] > row["breakout_level"]
    score += row["momentum"] > 0.15
    score += row["volume_ratio"] > 1.5
    return int(score)
