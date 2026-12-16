"""
Strategy assembly:

    core book (breakout ensemble or momentum ranking)
      -> optional volatility targeting on gross exposure
      -> optional blend with an SPY core holding

Each stage maps a BookResult (equity, gross exposure, trades) to a new one, so
`compare` can show what each stage adds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import BookResult, run_backtest
from config import Config


def market_regime(bench_close: pd.Series, cfg: Config) -> pd.Series:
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


def breakout_ensemble(data: dict[str, pd.DataFrame], bench_close: pd.Series, full_bench_close: pd.Series,
                      cfg: Config, member: pd.DataFrame | None = None) -> BookResult:
    """Equal-capital sub-books, one per breakout window. Each sub-book applies the
    15% / 8-name caps to its own equity, so total exposure to one name is still
    at most 15% at entry; the ensemble can hold up to 8 names per window."""
    market_ok = (market_regime(full_bench_close, cfg).reindex(bench_close.index)
                 if cfg.MARKET_FILTER else None)
    capital_each = cfg.INITIAL_CAPITAL / len(cfg.BREAKOUT_WINDOWS)
    books = [run_backtest(data, bench_close, cfg, breakout_days=w, capital=capital_each,
                          market_ok=market_ok, member=member) for w in cfg.BREAKOUT_WINDOWS]
    equity = sum(bk.equity for bk in books).rename("Strategy")
    long_value = sum(bk.gross * bk.equity for bk in books)
    trades = pd.concat([bk.trades.assign(window=w) for bk, w in zip(books, cfg.BREAKOUT_WINDOWS, strict=True)
                        if bk.trades is not None], ignore_index=True)
    return BookResult(equity=equity, gross=long_value / equity, trades=trades)


def tradable_mask(closes: pd.DataFrame, member: pd.DataFrame | None) -> pd.DataFrame:
    """True from a name's first to its last available close (and while it is a
    universe member, if `member` is given). Leaving the mask triggers a sale."""
    idx = closes.index.to_numpy()[:, None]
    first = closes.apply(pd.Series.first_valid_index).to_numpy()[None, :]
    last = closes.apply(pd.Series.last_valid_index).to_numpy()[None, :]
    alive = pd.DataFrame((idx >= first) & (idx <= last), index=closes.index, columns=closes.columns)
    if member is not None:
        alive &= member.reindex(index=closes.index, columns=closes.columns, fill_value=False).astype(bool)
    return alive


def defer_to_next_bar(targets: pd.DataFrame, has_bar: pd.DataFrame) -> pd.DataFrame:
    """A name with no bar on its trade day (halt, data gap) is traded on its next
    bar instead, unless a later rebalance for it comes first; until then it keeps
    its drifted weight (NaN target). A name with no further bars is never traded
    here (forced exits handle held names)."""
    ok = has_bar.reindex(index=targets.index, columns=targets.columns, fill_value=False)
    out = targets.where(ok)
    later: dict[pd.Timestamp, dict[str, float]] = {}
    for d, t in zip(*np.nonzero((targets.notna() & ~ok).to_numpy()), strict=True):
        day, name = targets.index[d], targets.columns[t]
        nxt_rebal = targets.index[d + 1] if d + 1 < len(targets) else None
        bars = has_bar.index[(has_bar.index > day) & has_bar[name].to_numpy()]
        if len(bars) and (nxt_rebal is None or bars[0] < nxt_rebal):
            later.setdefault(bars[0], {})[name] = float(targets.iat[d, t])
    if later:
        extra = pd.DataFrame.from_dict(later, orient="index").reindex(columns=targets.columns)
        out = extra.combine_first(out).sort_index()
    return out


def momentum_rotation(data: dict[str, pd.DataFrame], bench_close: pd.Series, full_bench_close: pd.Series,
                      cfg: Config, member: pd.DataFrame | None = None) -> BookResult:
    """Month-end ranking: if SPY is above its 200-day MA, target equal weight in
    the TOP_N names with the highest 12-1 momentum that are above their own 200-day
    MA; otherwise cash. Decided at the close of month-end t, traded at the close of
    t+1, then left to drift until the next rebalance. A name with no bar on the
    trade day is traded on its next bar. A held name that leaves the
    tradable set (universe exit, or end of its price history) is sold at the next
    close; after its last bar it is marked at its last close."""
    dates = bench_close.index
    closes = pd.DataFrame({t: df["Close"] for t, df in data.items()}).reindex(dates)
    tradable = tradable_mask(closes, member)
    # Indicators on each name's own bars, then aligned to trading days: a missing
    # bar must not blank a 200-day average for the next 200 days.
    mom_cols, trend_cols = {}, {}
    for t, df in data.items():
        c = df["Close"].shift(-cfg.PEEK_DAYS) if cfg.PEEK_DAYS else df["Close"]   # PEEK_DAYS: positive control only
        mom_cols[t] = c.shift(21) / c.shift(252) - 1
        trend_cols[t] = c > c.rolling(cfg.SLOW_MA).mean()
    momentum = pd.DataFrame(mom_cols).reindex(dates)
    above_trend = pd.DataFrame(trend_cols).reindex(dates, fill_value=False).astype(bool)
    regime = market_regime(full_bench_close, cfg).reindex(dates, fill_value=False).astype(bool)

    month_ends = closes.groupby(closes.index.to_period("M")).tail(1).index[:-1]  # last row may be mid-month
    rows: dict[pd.Timestamp, pd.Series] = {}
    for d in month_ends:
        w = pd.Series(0.0, index=closes.columns)
        if regime.at[d]:
            ok = above_trend.loc[d] & momentum.loc[d].notna() & tradable.loc[d]
            top = momentum.loc[d][ok].nlargest(cfg.MOMENTUM_TOP_N).index
            w[top] = 1.0 / cfg.MOMENTUM_TOP_N           # unfilled slots stay in cash
        rows[d] = w
    decisions = pd.DataFrame(rows).T

    # Trade day = next trading day after the decision.
    nxt = pd.Series(dates[1:], index=dates[:-1])
    targets = decisions.loc[decisions.index.isin(nxt.index)]
    targets.index = pd.DatetimeIndex(nxt.loc[targets.index])
    targets = defer_to_next_bar(targets, closes.notna())

    # Forced exits: a held name not tradable at t's close is sold at t+1's close.
    held = targets.reindex(dates).ffill().fillna(0.0) > 0
    exits = held & ~tradable.shift(1, fill_value=True)
    first_exit = exits & ~exits.shift(1, fill_value=False)
    if first_exit.to_numpy().any():
        exit_rows = pd.DataFrame(np.nan, index=dates, columns=closes.columns).where(~first_exit, 0.0)
        exit_rows = exit_rows.loc[first_exit.any(axis=1)]
        targets = exit_rows.combine_first(targets).sort_index()
        targets = targets.where(~exits.reindex(targets.index), 0.0)

    # Returns against the last available close: a missing bar books 0 that day and
    # the whole move on the next bar, instead of dropping it.
    returns = closes.ffill().pct_change(fill_method=None).fillna(0.0)
    port, turnover, gross = drifting_portfolio(targets, returns, cfg.COST_BPS)
    equity = (cfg.INITIAL_CAPITAL * (1 + port).cumprod()).rename("Strategy")

    log = decisions[decisions.sum(axis=1) > 0].apply(lambda r: ", ".join(r[r > 0].index), axis=1)
    return BookResult(equity=equity, gross=gross, turnover=turnover,
                      holdings=log.rename("holdings").reset_index())


def apply_vol_target(book: BookResult, cfg: Config) -> BookResult:
    """Scale the book's positions by L so its annualised volatility is about VOL_TARGET.

    L = target / sigma, where sigma is the book's realised vol over the invested
    days (gross > 5%) among the last VOL_LOOKBACK, capped at MAX_LEVERAGE. For a
    part-cash book this is above its all-days vol, so L is conservative. Using the book's returns (rather than
    return per unit of exposure) keeps the book's own sizing: a breakout book that
    is mostly cash is not levered up just because it is empty.

    Timing: L for day t uses returns to close t-2 and is set at close t-1, so the
    overlay, like the books, acts one bar after the information it uses.
    L multiplies positions and the book's own gross is at most 1, so overlay gross
    never exceeds MAX_LEVERAGE. L only moves when the target is more than VOL_BAND
    from it. Costs: the book's trades are already in its return; the overlay pays
    |L_t - L_{t-1}| * g_{t-1} plus borrow on exposure above 100% of equity. Holding
    L constant between changes is treated as costless (in practice it implies small
    daily rebalancing, about L(L-1) |r| g)."""
    r = book.equity.pct_change().fillna(0.0)
    g = book.gross.reindex(r.index).ffill().fillna(0.0)
    g_lag = g.shift(1).fillna(0.0)
    active = r.where(g_lag > 0.05)                                # vol of invested days only
    sigma = active.rolling(cfg.VOL_LOOKBACK, min_periods=cfg.VOL_LOOKBACK // 3).std().shift(2) * np.sqrt(252)
    target = (cfg.VOL_TARGET / sigma).clip(upper=cfg.MAX_LEVERAGE).to_numpy()

    lev = np.empty(len(r))
    cur = 1.0
    for i, x in enumerate(target):
        if np.isfinite(x) and abs(x / cur - 1) > cfg.VOL_BAND:
            cur = x
        lev[i] = cur
    L = pd.Series(lev, index=r.index)
    borrow = (L * np.maximum(g, g_lag) - 1).clip(lower=0) * cfg.BORROW_RATE / 252
    overlay_cost = L.diff().abs().fillna(0.0) * g_lag * cfg.COST_BPS / 10_000
    scaled = L * r - borrow - overlay_cost
    equity = (book.equity.iloc[0] * (1 + scaled).cumprod()).rename("Strategy")
    return BookResult(equity=equity, gross=L * g, trades=book.trades, holdings=book.holdings,
                      leverage=L)


def blend_with_core(book: BookResult, bench_close: pd.Series, cfg: Config) -> BookResult:
    """CORE_WEIGHT in SPY and the rest in the strategy, rebalanced at month ends
    with costs on the traded amount (weights drift in between)."""
    returns = pd.DataFrame({
        "strategy": book.equity.pct_change().fillna(0.0),
        "spy": bench_close.pct_change().reindex(book.equity.index).fillna(0.0),
    })
    month_ends = returns.groupby(returns.index.to_period("M")).tail(1).index[:-1]  # last row may be mid-month
    targets = pd.DataFrame({"strategy": 1 - cfg.CORE_WEIGHT, "spy": cfg.CORE_WEIGHT},
                           index=returns.index[:1].append(month_ends).unique())
    port, _, _ = drifting_portfolio(targets, returns, cfg.COST_BPS)
    equity = (book.equity.iloc[0] * (1 + port).cumprod()).rename("Strategy")
    # Approximate gross: strategy share (at target weight) times its exposure, plus the core.
    gross = (1 - cfg.CORE_WEIGHT) * book.gross + cfg.CORE_WEIGHT
    return BookResult(equity=equity, gross=gross, trades=book.trades, holdings=book.holdings)


def build_strategy(data: dict[str, pd.DataFrame], bench_close: pd.Series, full_bench_close: pd.Series,
                   cfg: Config, member: pd.DataFrame | None = None) -> BookResult:
    if cfg.STRATEGY == "momentum":
        book = momentum_rotation(data, bench_close, full_bench_close, cfg, member)
    else:
        book = breakout_ensemble(data, bench_close, full_bench_close, cfg, member)
    if cfg.VOL_TARGET:
        book = apply_vol_target(book, cfg)
    if cfg.CORE_WEIGHT:
        book = blend_with_core(book, bench_close, cfg)
    return book
