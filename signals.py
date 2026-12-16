"""
Technical indicators and the price-based entry signal.
Every value on day t only uses data up to and including day t (no peeking
into the future = no "look-ahead bias").
"""
import pandas as pd

import config as cfg


def add_indicators(df, breakout_days=None):
    breakout_days = breakout_days or cfg.BREAKOUT_DAYS
    df = df.copy()
    c = df["Close"]

    # Trend: moving averages
    df["sma_fast"] = c.rolling(cfg.FAST_MA).mean()
    df["sma_slow"] = c.rolling(cfg.SLOW_MA).mean()

    # Breakout level: highest high of the PREVIOUS N days
    df["breakout_level"] = df["High"].rolling(breakout_days).max().shift(1)

    # ATR (Average True Range): how much the stock typically moves per day.
    prev_close = c.shift(1)
    true_range = pd.concat(
        [df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["atr"] = true_range.rolling(14).mean()

    # RSI (Relative Strength Index, 0-100): above ~70 = overbought
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + gain / loss)

    # 12-1 momentum: return from 12 months ago to 1 month ago
    # (a well-documented factor in academic finance)
    df["momentum"] = c.shift(21) / c.shift(252) - 1

    # Volume spike: today's volume vs its 20-day average
    df["volume_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()

    # ---- The entry signal: all conditions must be true ----
    df["entry_signal"] = (
        (c > df["sma_slow"])                    # long-term uptrend
        & (df["sma_fast"] > df["sma_slow"])     # medium-term trend agrees
        & (c > df["breakout_level"])            # breaking out to a new 55-day high
        & (df["rsi"] < cfg.RSI_MAX)             # not over-stretched
        & (df["momentum"] > 0)                  # positive 12-1 momentum
    )
    return df


def score_latest(row):
    """A simple 0-5 'strength' score for today's scan table."""
    score = 0
    score += row["Close"] > row["sma_slow"]
    score += row["sma_fast"] > row["sma_slow"]
    score += row["Close"] > row["breakout_level"]
    score += row["momentum"] > 0.15
    score += row["volume_ratio"] > 1.5
    return int(score)
