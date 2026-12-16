"""
Event-driven backtest: replays history one day at a time, as if trading live.

Timing rules (to avoid cheating):
  - signals are computed at the CLOSE of day t
  - orders are filled at the OPEN of day t+1
  - stops are checked against each day's LOW; if the price gaps below the
    stop overnight, we get filled at the (worse) open price
  - every trade pays COST_BPS in costs
"""
import numpy as np
import pandas as pd

import config as cfg
import risk
from signals import add_indicators


def run_backtest(data, benchmark_close, breakout_days=None, capital=None, market_ok=None, member=None):
    """breakout_days: override the breakout window (used by the ensemble).
    capital: starting money for this run. market_ok: optional True/False series -
    when False (e.g. S&P 500 below its 200-day average) no NEW trades are opened.
    member: optional True/False table (dates x tickers) of which stocks are in the
    universe each day (see universe.py). New trades only in members; a stock that
    leaves the universe is sold at the next open."""
    dates = benchmark_close.index
    ind = {}
    for t, df in data.items():
        x = add_indicators(df, breakout_days).reindex(dates).ffill()
        # Before a stock listed (e.g. META pre-2012) there is no data: treat as "no signal"
        x["entry_signal"] = x["entry_signal"].astype("boolean").fillna(False).astype(bool)
        ind[t] = x
    cost = cfg.COST_BPS / 10_000

    cash = capital or cfg.INITIAL_CAPITAL
    positions = {}          # ticker -> dict(shares, entry, stop, highest, entry_date, risk)
    pending_buys, pending_sells = [], {}   # pending_sells: ticker -> exit reason
    equity_curve, trades = [], []

    def close_position(t, price, d, reason):
        nonlocal cash
        p = positions.pop(t)
        proceeds = p["shares"] * price * (1 - cost)
        cash += proceeds
        pnl = proceeds - p["cost_basis"]
        trades.append({
            "ticker": t, "entry_date": p["entry_date"], "exit_date": d,
            "entry": p["entry"], "exit": price, "pnl": pnl,
            "R": pnl / p["risk"] if p["risk"] > 0 else np.nan, "reason": reason,
        })

    for i, d in enumerate(dates):
        # --- 1. Execute yesterday's decisions at today's open ---
        for t, why in pending_sells.items():
            if t in positions:
                close_position(t, ind[t].at[d, "Open"], d, why)
        pending_sells = {}

        equity_now = cash + sum(p["shares"] * ind[t].at[d, "Open"] for t, p in positions.items())
        for t in pending_buys:
            if len(positions) >= cfg.MAX_POSITIONS or t in positions:
                continue
            o, atr = ind[t].at[d, "Open"], ind[t]["atr"].iloc[i - 1]
            if np.isnan(o) or np.isnan(atr):
                continue
            stop = risk.initial_stop(o, atr)
            shares = risk.position_size(equity_now, o, stop)
            outlay = shares * o * (1 + cost)
            if shares > 0 and outlay <= cash:
                cash -= outlay
                positions[t] = {"shares": shares, "entry": o, "stop": stop, "highest": o,
                                "entry_date": d, "cost_basis": outlay, "risk": shares * (o - stop)}
        pending_buys = []

        # --- 2. Intraday: did any stop get hit? ---
        for t in list(positions):
            p, row = positions[t], ind[t].loc[d]
            if row["Low"] <= p["stop"]:
                fill = min(row["Open"], p["stop"])   # gap-down -> worse fill
                close_position(t, fill, d, "stop")

        # --- 3. End of day: update stops, decide tomorrow's trades ---
        for t, p in positions.items():
            row = ind[t].loc[d]
            p["highest"] = max(p["highest"], row["Close"])
            p["stop"] = risk.trailing_stop(p["stop"], p["highest"], row["atr"])
            if member is not None and not member.at[d, t]:
                pending_sells[t] = "left universe"
            elif row["Close"] < row["sma_fast"]:
                pending_sells[t] = "trend exit"

        market_allows = market_ok is None or bool(market_ok.get(d, True))
        candidates = [t for t in ind if market_allows and t not in positions
                      and (member is None or bool(member.at[d, t]))
                      and bool(ind[t].at[d, "entry_signal"])]
        candidates.sort(key=lambda t: ind[t].at[d, "momentum"], reverse=True)  # strongest first
        free_slots = cfg.MAX_POSITIONS - len(positions) + len(pending_sells)
        pending_buys = candidates[:max(free_slots, 0)]

        equity_curve.append(cash + sum(p["shares"] * ind[t].at[d, "Close"] for t, p in positions.items()))

    equity = pd.Series(equity_curve, index=dates, name="Strategy")
    return equity, pd.DataFrame(trades)


def performance(equity, benchmark_close):
    """Standard metrics. Risk-free rate assumed 0 for simplicity."""
    r = equity.pct_change().dropna()
    b = benchmark_close.pct_change().reindex(r.index).fillna(0)
    years = len(r) / 252
    drawdown = equity / equity.cummax() - 1
    beta = np.cov(r, b)[0, 1] / np.var(b, ddof=1)
    return {
        "Total return": equity.iloc[-1] / equity.iloc[0] - 1,
        "CAGR": (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1,
        "Volatility": r.std() * np.sqrt(252),
        "Sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
        "Sortino": r.mean() / r[r < 0].std() * np.sqrt(252) if (r < 0).any() else np.nan,
        "Max drawdown": drawdown.min(),
        "Beta vs SPY": beta,
        "Alpha (ann.)": (r.mean() - beta * b.mean()) * 252,
    }


def trade_stats(trades):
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
