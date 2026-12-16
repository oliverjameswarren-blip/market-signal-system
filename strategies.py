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

from backtest import BookResult, run_backtest, trades_frame
from config import Config
from signals import momentum_inputs


def market_regime(bench_close: pd.Series, cfg: Config) -> pd.Series:
    """True on days SPY closes above its 200-day average."""
    return bench_close > bench_close.rolling(cfg.SLOW_MA).mean()


def drifting_portfolio(
    targets: pd.DataFrame, returns: pd.DataFrame, cost_bps: float
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Daily portfolio returns for a book rebalanced only on the rows of `targets`.

    targets: weights (rows = rebalance dates, already lagged to when the trade
    happens, at that day's close); NaN means "leave this name's drifted weight
    alone". Between rebalances weights drift with prices, and unallocated weight
    is cash at 0%. Cost is charged on |target - drifted|, the turnover actually
    traded. Returns (net daily returns, daily turnover, end-of-day weights)."""
    dates = returns.index
    targets = targets.reindex(columns=returns.columns)
    w = np.zeros(returns.shape[1])
    rets = returns.to_numpy()
    rebal = {dates.get_loc(d): targets.loc[d].to_numpy() for d in targets.index if d in dates}
    port, turn = np.zeros(len(dates)), np.zeros(len(dates))
    weights = np.zeros(returns.shape)
    for i in range(len(dates)):
        gross = w @ rets[i]                       # P&L on yesterday's close weights
        port[i] = gross
        w = w * (1 + rets[i]) / (1 + gross)       # drift to today's close
        if i in rebal:
            new = np.where(np.isnan(rebal[i]), w, rebal[i])
            turn[i] = np.abs(new - w).sum()
            port[i] = (1 + gross) * (1 - turn[i] * cost_bps / 10_000) - 1   # cost on today's NAV
            w = new
        weights[i] = w
    return (pd.Series(port, index=dates), pd.Series(turn, index=dates),
            pd.DataFrame(weights, index=dates, columns=returns.columns))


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
    frames = [bk.trades.assign(window=w) for bk, w in zip(books, cfg.BREAKOUT_WINDOWS, strict=True)
              if bk.trades is not None and not bk.trades.empty]
    trades = (pd.concat(frames, ignore_index=True) if frames
              else trades_frame([]).assign(window=pd.Series(dtype="int64")))
    return BookResult(equity=equity, gross=long_value / equity, trades=trades)


def write_off_days(closes: pd.DataFrame, grace: int) -> pd.DataFrame:
    """True on each day a name reaches `grace` trading days without a bar: the day
    a held position is written off. Known on that day, not before. A name that
    trades again later is an ordinary name again (re-listing, long halt)."""
    idx = np.arange(len(closes))[:, None]
    bars = closes.notna().to_numpy()
    seen = np.maximum.accumulate(np.where(bars, idx, -1), axis=0)
    return pd.DataFrame((seen >= 0) & (idx - seen == grace), index=closes.index, columns=closes.columns)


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


def _force_exit(targets: pd.DataFrame, exits: pd.DataFrame) -> pd.DataFrame:
    """Add a 0 target on the first day of each run of `exits`, and zero any
    scheduled target for that name while the run lasts."""
    first = exits & ~exits.shift(1, fill_value=False)
    if not first.to_numpy().any():
        return targets
    rows = pd.DataFrame(np.nan, index=exits.index, columns=exits.columns).where(~first, 0.0)
    targets = rows.loc[first.any(axis=1)].combine_first(targets).sort_index()
    return targets.where(~exits.reindex(targets.index, fill_value=False), 0.0)


def momentum_rotation(data: dict[str, pd.DataFrame], bench_close: pd.Series, full_bench_close: pd.Series,
                      cfg: Config, member: pd.DataFrame | None = None) -> BookResult:
    """Month-end ranking: if SPY is above its 200-day MA, target equal weight in
    the TOP_N names with the highest 12-1 momentum that are above their own 200-day
    MA; otherwise cash. Decided at the close of month-end t, traded at the close of
    t+1, then left to drift until the next rebalance. A name with no bar on the
    trade day is traded on its next bar. A held name that leaves the universe is
    sold at the next close; one with no bar for DELIST_GRACE days is written off
    at its last close x (1 + DELIST_RETURN), as in the breakout engine."""
    dates = bench_close.index
    closes = pd.DataFrame({t: df["Close"] for t, df in data.items()}).reindex(dates)
    in_universe = (pd.DataFrame(True, index=dates, columns=closes.columns) if member is None else
                   member.reindex(index=dates, columns=closes.columns, fill_value=False).astype(bool))
    # Indicators on each name's own bars, then aligned to trading days: a missing
    # bar must not blank a 200-day average for the next 200 days.
    mom_cols, trend_cols = {}, {}
    for t, df in data.items():
        mom_cols[t], trend_cols[t] = momentum_inputs(df["Close"], cfg)
    momentum = pd.DataFrame(mom_cols).reindex(dates)
    above_trend = pd.DataFrame(trend_cols).reindex(dates, fill_value=False).astype(bool)
    regime = market_regime(full_bench_close, cfg).reindex(dates, fill_value=False).astype(bool)

    month_ends = closes.groupby(closes.index.to_period("M")).tail(1).index[:-1]  # last row may be mid-month
    rows: dict[pd.Timestamp, pd.Series] = {}
    for d in month_ends:
        w = pd.Series(0.0, index=closes.columns)
        if regime.at[d]:
            ok = above_trend.loc[d] & momentum.loc[d].notna() & in_universe.loc[d]
            top = momentum.loc[d][ok].nlargest(cfg.MOMENTUM_TOP_N).index
            w[top] = 1.0 / cfg.MOMENTUM_TOP_N           # unfilled slots stay in cash
        rows[d] = w
    decisions = pd.DataFrame(rows).T

    # Trade day = next trading day after the decision.
    nxt = pd.Series(dates[1:], index=dates[:-1])
    targets = decisions.loc[decisions.index.isin(nxt.index)]
    targets.index = pd.DatetimeIndex(nxt.loc[targets.index])
    targets = defer_to_next_bar(targets, closes.notna())

    # Forced exits. A held name out of the universe at t's close is sold at t+1's
    # close (or its next bar). A held name with no bar for DELIST_GRACE days is
    # written off that day at its last close x (1 + DELIST_RETURN).
    held = targets.reindex(dates).ffill().fillna(0.0) > 0
    targets = _force_exit(targets, held & ~in_universe.shift(1, fill_value=True))
    targets = defer_to_next_bar(targets, closes.notna())
    write_off = write_off_days(closes, cfg.DELIST_GRACE)
    held = targets.reindex(dates).ffill().fillna(0.0) > 0
    targets = _force_exit(targets, held & write_off)

    # Returns against the last available close: a missing bar books 0 that day and
    # the whole move on the next bar, instead of dropping it.
    returns = closes.ffill().pct_change(fill_method=None).fillna(0.0)
    returns = returns.mask(write_off, cfg.DELIST_RETURN)
    port, turnover, weights = drifting_portfolio(targets, returns, cfg.COST_BPS)
    gross = weights.sum(axis=1)
    equity = (cfg.INITIAL_CAPITAL * (1 + port).cumprod()).rename("Strategy")

    # Decisions, i.e. what was chosen; a choice with no bar to trade on is not filled.
    log = decisions[decisions.sum(axis=1) > 0].apply(lambda r: ", ".join(r[r > 0].index), axis=1)
    return BookResult(equity=equity, gross=gross, turnover=turnover,
                      holdings=log.rename("holdings").reset_index())


def apply_vol_target(book: BookResult, cfg: Config) -> BookResult:
    """Scale positions by L = VOL_TARGET / sigma, capped at MAX_LEVERAGE, where sigma
    is the book's realised vol on its invested days (gross > 5%) in the last
    VOL_LOOKBACK. L for day t uses returns to t-2 and moves only when the target is
    more than VOL_BAND away. L = 1 until VOL_LOOKBACK // 3 invested days exist.
    Overlay costs: |dL| x gross when L changes; L(L - 1)|r| a day to hold L
    constant as the book moves; borrow above 100% gross. `trades` are the
    unlevered book's."""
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
    traded = L.diff().abs().fillna(0.0) * g_lag + (L * (L - 1)).abs() * r.abs()
    overlay_cost = traded * cfg.COST_BPS / 10_000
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
    port, _, w = drifting_portfolio(targets, returns, cfg.COST_BPS)
    equity = (book.equity.iloc[0] * (1 + port).cumprod()).rename("Strategy")
    gross = w["strategy"] * book.gross.reindex(w.index).fillna(0.0) + w["spy"]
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
