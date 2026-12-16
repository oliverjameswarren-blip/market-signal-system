"""
Strategy assembly:

    core book (breakout ensemble or momentum ranking)
      -> optional volatility targeting on gross exposure
      -> optional blend with an SPY core holding

Each stage maps an equity curve to a new one, so `compare` shows what each adds.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd

import config as cfg
from backtest import run_backtest


@contextmanager
def settings(**overrides: object) -> Iterator[None]:
    """Temporarily override config values: `with settings(VOL_TARGET=0.15): ...`"""
    old = {k: getattr(cfg, k) for k in overrides}
    for k, v in overrides.items():
        setattr(cfg, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(cfg, k, v)


def market_regime(bench_close: pd.Series) -> pd.Series:
    """True on days SPY closes above its 200-day average."""
    return bench_close > bench_close.rolling(cfg.SLOW_MA).mean()


def drifting_portfolio(
    targets: pd.DataFrame, returns: pd.DataFrame, cost_bps: float
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Daily portfolio returns for a book rebalanced only on the rows of `targets`.

    targets: weights (rows = rebalance dates, already lagged to when the trade
    happens, at that day's close); NaN means "leave this name's drifted weight
    alone". Between rebalances weights drift with prices, and unallocated weight
    is cash at 0%. Cost is charged on |target - drifted|, the turnover actually
    traded. Returns (net daily returns, daily turnover, end-of-day gross exposure)."""
    dates = returns.index
    targets = targets.reindex(columns=returns.columns)
    w = np.zeros(returns.shape[1])
    rets = returns.to_numpy()
    rebal = {dates.get_loc(d): targets.loc[d].to_numpy() for d in targets.index if d in dates}
    port, turn, gross_exp = np.zeros(len(dates)), np.zeros(len(dates)), np.zeros(len(dates))
    for i in range(len(dates)):
        gross = w @ rets[i]                       # P&L on yesterday's close weights
        port[i] = gross
        w = w * (1 + rets[i]) / (1 + gross)       # drift to today's close
        if i in rebal:
            new = np.where(np.isnan(rebal[i]), w, rebal[i])
            turn[i] = np.abs(new - w).sum()
            port[i] = (1 + gross) * (1 - turn[i] * cost_bps / 10_000) - 1   # cost on today's NAV
            w = new
        gross_exp[i] = w.sum()
    return pd.Series(port, index=dates), pd.Series(turn, index=dates), pd.Series(gross_exp, index=dates)


def breakout_ensemble(data, bench_close, full_bench_close, member=None):
    """Equal-capital sub-books, one per breakout window. Each sub-book applies the
    15% / 8-name caps to its own equity, so total exposure to one name is still
    at most 15% at entry; the ensemble can hold up to 8 names per window."""
    market_ok = market_regime(full_bench_close).reindex(bench_close.index) if cfg.MARKET_FILTER else None
    windows = cfg.BREAKOUT_WINDOWS
    capital_each = cfg.INITIAL_CAPITAL / len(windows)
    curves, gross, all_trades = [], [], []
    for w in windows:
        eq, tr = run_backtest(data, bench_close, breakout_days=w, capital=capital_each,
                              market_ok=market_ok, member=member)
        curves.append(eq)
        gross.append(eq.attrs["gross_exposure"] * eq)
        all_trades.append(tr.assign(window=w))
    equity = sum(curves).rename("Strategy")
    equity.attrs["gross_exposure"] = sum(gross) / equity
    return equity, pd.concat(all_trades, ignore_index=True)


def momentum_rotation(data, bench_close, full_bench_close, member=None):
    """Month-end ranking: if SPY is above its 200-day MA, target equal weight in
    the TOP_N names with the highest 12-1 momentum that are above their own 200-day
    MA; otherwise cash. Decided at the close of month-end t, traded at the close of
    t+1 (one day of implementation lag), then left to drift until the next rebalance.
    A name that leaves the universe is sold at the next close."""
    dates = bench_close.index
    closes = pd.DataFrame({t: df["Close"] for t, df in data.items()}).reindex(dates)
    if member is not None:
        member = member.reindex(index=dates, columns=closes.columns, fill_value=False).astype(bool)
    momentum = closes.shift(21) / closes.shift(252) - 1
    above_trend = closes > closes.rolling(cfg.SLOW_MA).mean()
    regime = market_regime(full_bench_close).reindex(dates).fillna(False)

    month_ends = closes.groupby(closes.index.to_period("M")).tail(1).index
    decisions = {}
    for d in month_ends:
        w = pd.Series(0.0, index=closes.columns)
        if regime.at[d]:
            ok = above_trend.loc[d] & momentum.loc[d].notna()
            if member is not None:
                ok &= member.loc[d]
            top = momentum.loc[d][ok].nlargest(cfg.MOMENTUM_TOP_N).index
            w[top] = 1.0 / cfg.MOMENTUM_TOP_N           # unfilled slots stay in cash
        decisions[d] = w
    decisions = pd.DataFrame(decisions).T

    # Trade day = next trading day after the decision; universe exits are extra rebalances.
    nxt = pd.Series(dates[1:], index=dates[:-1])
    targets = decisions.loc[decisions.index.isin(nxt.index)]
    targets.index = nxt.loc[targets.index]
    if member is not None:
        # A held name that left the universe at t's close is sold at t+1's close.
        held = targets.reindex(dates).ffill().fillna(0.0) > 0
        exits = held & ~member.shift(1, fill_value=False)
        first_exit = exits & ~exits.shift(1, fill_value=False)
        exit_rows = pd.DataFrame(np.nan, index=dates, columns=closes.columns).where(~first_exit, 0.0)
        exit_rows = exit_rows.loc[first_exit.any(axis=1)]
        targets = exit_rows.combine_first(targets).sort_index()
        targets = targets.where(~exits.reindex(targets.index), 0.0)

    returns = closes.pct_change(fill_method=None).fillna(0.0)
    port, turnover, gross = drifting_portfolio(targets, returns, cfg.COST_BPS)
    equity = cfg.INITIAL_CAPITAL * (1 + port).cumprod()
    equity.attrs["gross_exposure"] = gross
    equity.attrs["turnover"] = turnover

    log = decisions[decisions.sum(axis=1) > 0].apply(lambda r: ", ".join(r[r > 0].index), axis=1)
    return equity.rename("Strategy"), log.rename("holdings").reset_index()


def apply_vol_target(equity: pd.Series) -> pd.Series:
    """Scale the book's gross exposure towards VOL_TARGET annualised volatility,
    using volatility of the positions' returns measured up to yesterday.

    The book's return is gross_exposure * position_return (the rest is cash at 0%),
    so leverage L = target / position_vol multiplies the positions, not the cash.
    Borrow is charged only on L * gross_exposure above 100% of equity, and
    MAX_LEVERAGE caps L * gross_exposure."""
    r = equity.pct_change().fillna(0.0)
    gross = equity.attrs.get("gross_exposure", pd.Series(1.0, index=equity.index)).reindex(equity.index).ffill()
    g_lag = gross.shift(1).fillna(0.0)
    pos_ret = (r / g_lag).where(g_lag > 0.05, 0.0)               # return per unit of exposure
    pos_vol = pos_ret.rolling(60).std().shift(1) * np.sqrt(252)
    lev = (cfg.VOL_TARGET / pos_vol).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    lev = np.minimum(lev, cfg.MAX_LEVERAGE / g_lag.where(g_lag > 0.05, 1.0))
    exposure = lev * g_lag
    borrow = (exposure - 1).clip(lower=0) * cfg.BORROW_RATE / 252
    turnover_cost = (exposure.diff().abs().fillna(0.0)) * cfg.COST_BPS / 10_000
    scaled = lev * r - borrow - turnover_cost
    return (equity.iloc[0] * (1 + scaled).cumprod()).rename("Strategy")


def blend_with_core(equity: pd.Series, bench_close: pd.Series) -> pd.Series:
    """CORE_WEIGHT in SPY and the rest in the strategy, rebalanced at month ends
    with costs on the traded amount (weights drift in between)."""
    returns = pd.DataFrame({
        "strategy": equity.pct_change().fillna(0.0),
        "spy": bench_close.pct_change().reindex(equity.index).fillna(0.0),
    })
    month_ends = returns.groupby(returns.index.to_period("M")).tail(1).index
    targets = pd.DataFrame({"strategy": 1 - cfg.CORE_WEIGHT, "spy": cfg.CORE_WEIGHT},
                           index=returns.index[:1].append(month_ends).unique())
    port, _, _ = drifting_portfolio(targets, returns, cfg.COST_BPS)
    return (equity.iloc[0] * (1 + port).cumprod()).rename("Strategy")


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


def describe_settings() -> str:
    return (f"universe={cfg.UNIVERSE} | {cfg.STRATEGY} | windows={cfg.BREAKOUT_WINDOWS} | "
            f"market_filter={cfg.MARKET_FILTER} | vol_target={cfg.VOL_TARGET} | core={cfg.CORE_WEIGHT} | "
            f"top_n={cfg.MOMENTUM_TOP_N} | cost_bps={cfg.COST_BPS}")
