"""
Builds the full strategy from the switches in config.py:

    core strategy (breakout ensemble OR momentum ranking)
      -> volatility targeting (optional)
      -> blend with an S&P 500 core holding (optional)

Each step turns an equity curve into a new equity curve, so you can see
exactly what every idea adds or takes away.
"""
from contextlib import contextmanager

import numpy as np
import pandas as pd

import config as cfg
from backtest import run_backtest


@contextmanager
def settings(**overrides):
    """Temporarily change config values, e.g. with settings(VOL_TARGET=0.15): ...
    Used by the 'compare' command to test many versions in one go."""
    old = {k: getattr(cfg, k) for k in overrides}
    for k, v in overrides.items():
        setattr(cfg, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(cfg, k, v)


def market_regime(bench_close):
    """True on days the S&P 500 closes above its 200-day average."""
    return bench_close > bench_close.rolling(cfg.SLOW_MA).mean()


# ---------- Core strategy A: breakout, optionally as an ensemble ----------
def breakout_ensemble(data, bench_close, full_bench_close, member=None):
    market_ok = market_regime(full_bench_close).reindex(bench_close.index) if cfg.MARKET_FILTER else None
    windows = cfg.BREAKOUT_WINDOWS
    capital_each = cfg.INITIAL_CAPITAL / len(windows)
    curves, all_trades = [], []
    for w in windows:
        eq, tr = run_backtest(data, bench_close, breakout_days=w, capital=capital_each,
                              market_ok=market_ok, member=member)
        curves.append(eq)
        all_trades.append(tr.assign(window=w))
    return sum(curves).rename("Strategy"), pd.concat(all_trades, ignore_index=True)


# ---------- Core strategy B: monthly momentum ranking ----------
def momentum_rotation(data, bench_close, full_bench_close, member=None):
    """At each month end: if the S&P 500 is above its 200-day average, hold the
    TOP_N stocks with the highest 12-1 momentum (and above their own 200-day
    average), equal weight. Otherwise hold cash.
    Timing: decided at the close, positions start from the NEXT day's close
    (deliberately conservative).
    member: optional dates x tickers True/False table; only members can be picked,
    and a holding that leaves the universe is sold (its slot goes to cash)."""
    dates = bench_close.index
    closes = pd.DataFrame({t: df["Close"] for t, df in data.items()}).reindex(dates).ffill()
    if member is not None:
        member = member.reindex(index=dates, columns=closes.columns, fill_value=False).astype(bool)
    momentum = closes.shift(21) / closes.shift(252) - 1
    above_trend = closes > closes.rolling(cfg.SLOW_MA).mean()
    regime = market_regime(full_bench_close).reindex(dates).fillna(False)

    month_ends = closes.groupby(closes.index.to_period("M")).tail(1).index
    weights = pd.DataFrame(np.nan, index=dates, columns=closes.columns)
    for d in month_ends:
        w = pd.Series(0.0, index=closes.columns)
        if regime.at[d]:
            ok = above_trend.loc[d] & momentum.loc[d].notna()
            if member is not None:
                ok &= member.loc[d]
            eligible = momentum.loc[d][ok]
            top = eligible.nlargest(cfg.MOMENTUM_TOP_N).index
            if len(top):
                w[top] = 1.0 / cfg.MOMENTUM_TOP_N    # unfilled slots stay in cash
        weights.loc[d] = w
    weights = weights.ffill().fillna(0.0)
    if member is not None:
        weights = weights.where(member, 0.0)          # sell as soon as a stock leaves the universe

    held = weights.shift(2).fillna(0.0)               # decide day t, hold from close t+1
    daily_returns = closes.pct_change().fillna(0.0)
    turnover = held.diff().abs().sum(axis=1).fillna(0.0)
    port_ret = (held * daily_returns).sum(axis=1) - turnover * cfg.COST_BPS / 10_000
    equity = cfg.INITIAL_CAPITAL * (1 + port_ret).cumprod()

    # A simple log of monthly holdings, in place of individual trades
    log = weights.loc[month_ends]
    log = log[log.sum(axis=1) > 0].apply(lambda r: ", ".join(r[r > 0].index), axis=1)
    return equity.rename("Strategy"), log.rename("holdings").reset_index()


# ---------- Overlay 1: volatility targeting ----------
def apply_vol_target(equity):
    """Scale exposure so the strategy aims for VOL_TARGET annual volatility.
    Uses volatility measured up to YESTERDAY only. Borrowing above 100% costs
    BORROW_RATE per year. (A simplification: it scales the whole strategy's
    returns rather than each position.)"""
    r = equity.pct_change().fillna(0.0)
    realised_vol = r.rolling(60).std().shift(1) * np.sqrt(252)
    exposure = (cfg.VOL_TARGET / realised_vol).clip(upper=cfg.MAX_LEVERAGE).fillna(1.0)
    borrow_cost = (exposure - 1).clip(lower=0) * cfg.BORROW_RATE / 252
    scaled = exposure * r - borrow_cost
    return (equity.iloc[0] * (1 + scaled).cumprod()).rename("Strategy")


# ---------- Overlay 2: core S&P 500 blend ----------
def blend_with_core(equity, bench_close):
    """CORE_WEIGHT in the S&P 500, the rest in the strategy, rebalanced daily
    (a simplification: in real life you'd rebalance monthly or quarterly)."""
    r = equity.pct_change().fillna(0.0)
    b = bench_close.pct_change().reindex(r.index).fillna(0.0)
    blended = cfg.CORE_WEIGHT * b + (1 - cfg.CORE_WEIGHT) * r
    return (equity.iloc[0] * (1 + blended).cumprod()).rename("Strategy")


def build_strategy(data, bench_close, full_bench_close, member=None):
    if cfg.STRATEGY == "momentum":
        equity, log = momentum_rotation(data, bench_close, full_bench_close, member)
    else:
        equity, log = breakout_ensemble(data, bench_close, full_bench_close, member)
    if cfg.VOL_TARGET:
        equity = apply_vol_target(equity)
    if cfg.CORE_WEIGHT:
        equity = blend_with_core(equity, bench_close)
    return equity, log


def describe_settings():
    return (f"universe={getattr(cfg, 'UNIVERSE', 'static')} | {cfg.STRATEGY} | windows={cfg.BREAKOUT_WINDOWS} | market_filter={cfg.MARKET_FILTER} | "
            f"vol_target={cfg.VOL_TARGET} | core={cfg.CORE_WEIGHT}")
