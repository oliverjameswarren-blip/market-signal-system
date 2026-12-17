"""
Event-driven backtest of the breakout strategy, one bar at a time.

Timing:
  - signals use data up to the close of day t
  - orders fill at the open of day t+1
  - stops are checked against each day's low; a gap through the stop fills at the open
  - every fill pays COST_BPS per side
  - a ticker with no bar on a day (pre-listing, halt) cannot be traded that day;
    open positions are valued at the last close
  - a held name with no bar for DELIST_GRACE trading days is treated as delisted
    and closed at its last close x (1 + DELIST_RETURN). The engine only learns this
    as the days pass; it never looks at where a price series ends.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

import risk
from config import Config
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


@dataclass(frozen=True)
class Trade:
    """R = pnl / (shares x (entry - initial stop)); costs are in pnl, not in the
    risk, so a clean stop-out is slightly worse than -1R."""
    ticker: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry: float
    exit: float
    pnl: float
    R: float
    reason: str


TRADE_COLUMNS = [f.name for f in Trade.__dataclass_fields__.values()]


@dataclass(frozen=True)
class BookResult:
    """Output of every strategy stage. gross = end-of-day long market value / equity."""
    equity: pd.Series
    gross: pd.Series
    trades: pd.DataFrame | None = None       # breakout books
    turnover: pd.Series | None = None        # weight-based books
    holdings: pd.DataFrame | None = None     # momentum rebalance log
    leverage: pd.Series | None = None        # vol-target overlay


def run_backtest(
    data: dict[str, pd.DataFrame],
    benchmark_close: pd.Series,
    cfg: Config,
    breakout_days: int | None = None,
    capital: float | None = None,
    market_ok: pd.Series | None = None,
    member: pd.DataFrame | None = None,
) -> BookResult:
    """breakout_days: override the breakout window (used by the ensemble).
    market_ok: bool series; when False no new entries are opened.
    member: bool frame (dates x tickers); entries only in members, and a name
    that leaves the universe is sold at the next open."""
    dates = benchmark_close.index
    tickers = list(data)
    col_of = {t: k for k, t in enumerate(tickers)}
    cols = ["Open", "Low", "Close", "atr", "sma_fast", "momentum"]
    arr, has_bar, signal, mark, last_seen = {}, {}, {}, {}, {}
    for t in tickers:
        x = add_indicators(data[t], cfg, breakout_days).reindex(dates)
        arr[t] = {c: x[c].to_numpy(dtype=float) for c in cols}
        has_bar[t] = x["Open"].notna().to_numpy()
        signal[t] = x["entry_signal"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        mark[t] = x["Close"].ffill().to_numpy(dtype=float)   # valuation only; never traded on
        # index of the most recent bar on or before each day
        last_seen[t] = np.maximum.accumulate(np.where(has_bar[t], np.arange(len(dates)), -1))
    mem = None if member is None else member.reindex(index=dates, columns=tickers, fill_value=False).to_numpy(bool)
    mkt = None if market_ok is None else market_ok.reindex(dates).fillna(True).to_numpy(bool)
    cost = cfg.COST_BPS / 10_000

    cash = float(capital or cfg.INITIAL_CAPITAL)
    positions: dict[str, Position] = {}
    pending_buys: list[str] = []
    pending_sells: dict[str, str] = {}          # ticker -> exit reason
    equity_curve: list[float] = []
    gross_curve: list[float] = []
    trades: list[Trade] = []

    def close_position(t: str, price: float, d: pd.Timestamp, reason: str) -> None:
        nonlocal cash
        p = positions.pop(t)
        proceeds = p.shares * price * (1 - cost)
        cash += proceeds
        pnl = proceeds - p.cost_basis
        trades.append(Trade(t, p.entry_date, d, p.entry, price, pnl,
                            pnl / p.risk if p.risk > 0 else np.nan, reason))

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
            stop = risk.initial_stop(o, atr, cfg.STOP_ATR)
            shares = risk.position_size(equity_open, o, stop, cfg.RISK_PER_TRADE, cfg.MAX_POSITION_PCT)
            shares = min(shares, int(cash // (o * (1 + cost))))      # 8 x 15% can exceed the cash left
            outlay = shares * o * (1 + cost)
            if shares > 0 and shares * o >= cfg.MIN_POSITION_PCT * equity_open:
                cash -= outlay
                positions[t] = Position(shares, o, stop, -np.inf, d, outlay, shares * (o - stop))
        pending_buys = []

        # 2. Intraday stops
        for t in list(positions):
            if has_bar[t][i] and arr[t]["Low"][i] <= positions[t].stop:
                close_position(t, min(arr[t]["Open"][i], positions[t].stop), d, "stop")

        # 3. Close: write off names gone too long, update stops, queue orders
        for t in [t for t in positions if i - last_seen[t][i] == cfg.DELIST_GRACE]:
            close_position(t, mark[t][i] * (1 + cfg.DELIST_RETURN), d, "delisted")
            pending_sells.pop(t, None)
        for t, p in positions.items():
            if not has_bar[t][i]:
                continue
            p.highest = max(p.highest, arr[t]["Close"][i])
            p.stop = risk.trailing_stop(p.stop, p.highest, arr[t]["atr"][i], cfg.TRAIL_ATR)
            if mem is not None and not mem[i, col_of[t]]:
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

    return BookResult(
        equity=pd.Series(equity_curve, index=dates, name="Strategy"),
        gross=pd.Series(gross_curve, index=dates),
        trades=trades_frame(trades),
    )


def trades_frame(trades: list[Trade]) -> pd.DataFrame:
    """Trades as a DataFrame with fixed dtypes, so an empty book concatenates
    cleanly with a non-empty one."""
    df = pd.DataFrame([asdict(tr) for tr in trades], columns=TRADE_COLUMNS)
    df = df.astype({c: "float64" for c in ("entry", "exit", "pnl", "R")}).astype({"ticker": str, "reason": str})
    for c in ("entry_date", "exit_date"):
        df[c] = pd.to_datetime(df[c])
    return df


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


def trades_in_window(trades: pd.DataFrame, start: str, end: str | None) -> pd.DataFrame:
    """Trades opened and closed inside [start, end]. Filtering on entry date alone
    would let a trade opened before `end` bring in an exit price from after it."""
    keep = trades.entry_date >= pd.Timestamp(start)
    if end is not None:
        keep &= trades.exit_date <= pd.Timestamp(end)
    return trades[keep]
