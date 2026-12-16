"""
Event-driven backtest of the breakout strategy, one bar at a time.

Timing:
  - signals use data up to the close of day t
  - orders fill at the open of day t+1
  - stops are checked against each day's low; a gap through the stop fills at the open
  - every fill pays COST_BPS per side
  - a ticker with no bar on a day (pre-listing, halt, after delisting) cannot be
    traded that day; open positions are valued at the last close
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config as cfg
import risk
from signals import add_indicators


@dataclass
class Position:
    shares: int
    entry: float
    stop: float
    highest: float
    entry_date: pd.Timestamp
    cost_basis: float
    risk: float


def run_backtest(
    data: dict[str, pd.DataFrame],
    benchmark_close: pd.Series,
    breakout_days: int | None = None,
    capital: float | None = None,
    market_ok: pd.Series | None = None,
    member: pd.DataFrame | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Returns (equity, trades). equity.attrs["gross_exposure"] holds the daily
    long market value / equity, used by the volatility-targeting overlay.

    breakout_days: override the breakout window (used by the ensemble).
    market_ok: bool series; when False no new entries are opened.
    member: bool frame (dates x tickers); entries only in members, and a name
    that leaves the universe is sold at the next open."""
    dates = benchmark_close.index
    tickers = list(data)
    cols = ["Open", "Low", "Close", "atr", "sma_fast", "momentum"]
    arr, has_bar, signal, mark = {}, {}, {}, {}
    for t in tickers:
        x = add_indicators(data[t], breakout_days).reindex(dates)
        arr[t] = {c: x[c].to_numpy(dtype=float) for c in cols}
        has_bar[t] = x["Open"].notna().to_numpy()
        signal[t] = x["entry_signal"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        mark[t] = x["Close"].ffill().to_numpy(dtype=float)   # valuation only; never traded on
    mem = None if member is None else member.reindex(index=dates, columns=tickers, fill_value=False).to_numpy(bool)
    mkt = None if market_ok is None else market_ok.reindex(dates).fillna(True).to_numpy(bool)
    cost = cfg.COST_BPS / 10_000

    cash = float(capital or cfg.INITIAL_CAPITAL)
    positions: dict[str, Position] = {}
    pending_buys: list[str] = []
    pending_sells: dict[str, str] = {}          # ticker -> exit reason
    equity_curve, gross_curve, trades = [], [], []

    def close_position(t: str, price: float, d: pd.Timestamp, reason: str) -> None:
        nonlocal cash
        p = positions.pop(t)
        proceeds = p.shares * price * (1 - cost)
        cash += proceeds
        pnl = proceeds - p.cost_basis
        trades.append({
            "ticker": t, "entry_date": p.entry_date, "exit_date": d,
            "entry": p.entry, "exit": price, "pnl": pnl,
            "R": pnl / p.risk if p.risk > 0 else np.nan, "reason": reason,
        })

    for i, d in enumerate(dates):
        # 1. Execute yesterday's decisions at today's open
        for t, why in list(pending_sells.items()):
            if t in positions and has_bar[t][i]:
                close_position(t, arr[t]["Open"][i], d, why)
        pending_sells = {t: why for t, why in pending_sells.items() if t in positions}

        equity_open = cash + sum(
            p.shares * (arr[t]["Open"][i] if has_bar[t][i] else mark[t][i]) for t, p in positions.items()
        )
        for t in pending_buys:
            if i == 0 or len(positions) >= cfg.MAX_POSITIONS or t in positions or not has_bar[t][i]:
                continue
            o, atr = arr[t]["Open"][i], arr[t]["atr"][i - 1]      # ATR known at yesterday's close
            if np.isnan(atr):
                continue
            stop = risk.initial_stop(o, atr)
            shares = risk.position_size(equity_open, o, stop)
            outlay = shares * o * (1 + cost)
            if shares > 0 and outlay <= cash:
                cash -= outlay
                positions[t] = Position(shares, o, stop, o, d, outlay, shares * (o - stop))
        pending_buys = []

        # 2. Intraday stops
        for t in list(positions):
            if has_bar[t][i] and arr[t]["Low"][i] <= positions[t].stop:
                close_position(t, min(arr[t]["Open"][i], positions[t].stop), d, "stop")

        # 3. Close: update stops, queue tomorrow's orders
        for t, p in positions.items():
            if not has_bar[t][i]:
                continue
            p.highest = max(p.highest, arr[t]["Close"][i])
            p.stop = risk.trailing_stop(p.stop, p.highest, arr[t]["atr"][i])
            if mem is not None and not mem[i, tickers.index(t)]:
                pending_sells[t] = "left universe"
            elif arr[t]["Close"][i] < arr[t]["sma_fast"][i]:
                pending_sells[t] = "trend exit"

        if mkt is None or mkt[i]:
            candidates = [t for k, t in enumerate(tickers) if signal[t][i] and t not in positions
                          and (mem is None or mem[i, k])]
            candidates.sort(key=lambda t: arr[t]["momentum"][i], reverse=True)
            free_slots = cfg.MAX_POSITIONS - len(positions) + len(pending_sells)
            pending_buys = candidates[:max(free_slots, 0)]

        long_value = sum(p.shares * mark[t][i] for t, p in positions.items())
        equity_curve.append(cash + long_value)
        gross_curve.append(long_value / equity_curve[-1])

    equity = pd.Series(equity_curve, index=dates, name="Strategy")
    equity.attrs["gross_exposure"] = pd.Series(gross_curve, index=dates)
    return equity, pd.DataFrame(trades)


def performance(equity: pd.Series, benchmark_close: pd.Series) -> dict[str, float]:
    """Annualised metrics from daily returns; risk-free rate taken as 0."""
    r = equity.pct_change().dropna()
    b = benchmark_close.pct_change().reindex(r.index).fillna(0)
    years = len(r) / 252
    drawdown = equity / equity.cummax() - 1
    beta = np.cov(r, b)[0, 1] / np.var(b, ddof=1)
    downside_dev = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    return {
        "Total return": equity.iloc[-1] / equity.iloc[0] - 1,
        "CAGR": (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1,
        "Volatility": r.std() * np.sqrt(252),
        "Sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
        "Sortino": r.mean() / downside_dev * np.sqrt(252) if downside_dev > 0 else np.nan,
        "Max drawdown": drawdown.min(),
        "Beta vs SPY": beta,
        "Alpha (ann.)": (r.mean() - beta * b.mean()) * 252,
    }


def trade_stats(trades: pd.DataFrame) -> dict[str, float]:
    if trades.empty:
        return {"Trades": 0}
    wins, losses = trades[trades.pnl > 0], trades[trades.pnl <= 0]
    return {
        "Trades": len(trades),
        "Win rate": len(wins) / len(trades),
        "Avg R per trade": trades.R.mean(),
        "Profit factor": wins.pnl.sum() / abs(losses.pnl.sum()) if len(losses) else np.inf,
        "Avg holding (days)": (trades.exit_date - trades.entry_date).dt.days.mean(),
    }
