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

    df["momentum"] = momentum_12_1(c)

    # Volume relative to its 20-day average (scan output only)
    df["volume_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()

    df["entry_signal"] = (
        (c > df["sma_slow"])
        & (df["sma_fast"] > df["sma_slow"])
        & (c > df["breakout_level"])
        & (df["rsi"] < cfg.RSI_MAX)
        & (df["momentum"] > 0)
    )
    return df


def momentum_12_1(close: pd.Series) -> pd.Series:
    """Return from 12 months ago to 1 month ago (Jegadeesh & Titman 1993); the
    latest month is skipped because of short-term reversal."""
    return close.shift(21) / close.shift(252) - 1


def momentum_inputs(close: pd.Series, cfg: Config) -> tuple[pd.Series, pd.Series]:
    """What the momentum book ranks on, from one name's own bars: 12-1 momentum
    and whether the close is above its SLOW_MA-day average."""
    return momentum_12_1(close), close > close.rolling(cfg.SLOW_MA).mean()


def score_latest(row: pd.Series) -> int:
    """0-5 count of trend conditions met, used to sort the live scan."""
    score = 0
    score += row["Close"] > row["sma_slow"]
    score += row["sma_fast"] > row["sma_slow"]
    score += row["Close"] > row["breakout_level"]
    score += row["momentum"] > 0.15
    score += row["volume_ratio"] > 1.5
    return int(score)
