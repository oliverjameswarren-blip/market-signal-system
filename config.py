"""All tunable parameters, as one immutable object passed explicitly to every stage.

Variants are built with `DEFAULT.replace(VOL_TARGET=0.15)`; nothing mutates a
shared module, so tests are isolated and variants could run in parallel.
"""
from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # Static universe: the 20 largest US companies by market cap at the start of
    # 2014, fixed as of that date. (v0.1 used today's largest companies; see
    # README "Known gaps".)
    WATCHLIST: tuple[str, ...] = (
        "AAPL", "XOM", "GOOGL", "MSFT", "BRK-B", "GE", "JNJ", "WMT", "CVX", "WFC",
        "PG", "JPM", "IBM", "PFE", "T", "VZ", "ORCL", "KO", "MRK", "INTC",
    )
    UNIVERSE: str = "static"          # "static" = WATCHLIST; "djia" = point-in-time Dow (universe.py)
    BENCHMARK: str = "SPY"
    START_DATE: str = "2012-01-01"    # 2012-13 is indicator warm-up

    # Capital and risk
    INITIAL_CAPITAL: float = 100_000
    RISK_PER_TRADE: float = 0.01      # equity lost if the initial stop fills exactly
    MAX_POSITION_PCT: float = 0.15    # max weight per name at entry
    MAX_POSITIONS: int = 8
    MIN_POSITION_PCT: float = 0.02    # skip an entry smaller than this (leftover cash would fill a slot)
    COST_BPS: float = 10              # per side: commission + half-spread + slippage

    # Breakout entry
    FAST_MA: int = 50
    SLOW_MA: int = 200
    BREAKOUT_DAYS: int = 55           # close above the prior 55-day high
    RSI_MAX: float = 80

    # Exits
    STOP_ATR: float = 2.5             # initial stop = entry - 2.5 ATR
    TRAIL_ATR: float = 3.0            # trailing stop = highest close since entry - 3 ATR
    TARGET_R: float = 2.0             # reference target in live alerts only

    # Delisting: a held name with no bar for DELIST_GRACE days is closed at its
    # last close x (1 + DELIST_RETURN). -30% is Shumway's (1997) average for
    # performance delistings; a cash takeover is nearer 0, so this errs low.
    DELIST_GRACE: int = 5
    DELIST_RETURN: float = -0.30

    # Sample split; the holdout stays hidden unless --holdout is passed (not yet opened)
    DEV_START: str = "2014-01-01"
    DEV_END: str = "2021-12-31"
    HOLDOUT_START: str = "2022-01-01"

    # Strategy variants (see `main.py compare`)
    STRATEGY: str = "breakout"        # "breakout" or "momentum"
    BREAKOUT_WINDOWS: tuple[int, ...] = (55,)   # >1 window = equal-capital ensemble
    MARKET_FILTER: bool = False       # new entries only while SPY > its 200-day MA
    MOMENTUM_TOP_N: int = 5           # top-N by 12-1 momentum, equal weight, monthly

    VOL_TARGET: float | None = None   # annualised book vol target, e.g. 0.15
    VOL_LOOKBACK: int = 60            # days of position returns for the vol estimate
    VOL_BAND: float = 0.10            # leave leverage alone unless the target moves >10% from it
    MAX_LEVERAGE: float = 1.5         # cap on leverage applied to the book (so on gross / equity)
    BORROW_RATE: float = 0.05         # annual rate on exposure above 100% of equity

    CORE_WEIGHT: float = 0.0          # fraction in SPY, rebalanced monthly

    def replace(self, **changes: object) -> Config:
        return dataclasses.replace(self, **changes)  # type: ignore[arg-type]

    def describe(self) -> str:
        """Trial identity for the experiment log: the headline settings, then every
        other field that differs from the defaults (so no two configs collide)."""
        head = (f"universe={self.UNIVERSE} | {self.STRATEGY} | windows={list(self.BREAKOUT_WINDOWS)} | "
                f"market_filter={self.MARKET_FILTER} | vol_target={self.VOL_TARGET} | "
                f"core={self.CORE_WEIGHT} | top_n={self.MOMENTUM_TOP_N} | cost_bps={self.COST_BPS}")
        shown = {"UNIVERSE", "STRATEGY", "BREAKOUT_WINDOWS", "MARKET_FILTER", "VOL_TARGET",
                 "CORE_WEIGHT", "MOMENTUM_TOP_N", "COST_BPS", "WATCHLIST"}
        extra = [f"{f.name}={getattr(self, f.name)}" for f in dataclasses.fields(self)
                 if f.name not in shown and getattr(self, f.name) != f.default]
        if self.UNIVERSE == "static" and self.WATCHLIST != Config.WATCHLIST:
            extra.append("watchlist=" + hashlib.sha1(" ".join(self.WATCHLIST).encode()).hexdigest()[:8])
        return " | ".join([head, *extra])


DEFAULT = Config()
