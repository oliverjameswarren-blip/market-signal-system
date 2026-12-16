"""
Null test for look-ahead, with a positive control.

Null: run the strategies unchanged on simulated prices with zero expected return
(data.simulate_ohlc, drift=0). A rule that uses only past data has zero expected
gross P&L on a martingale, so at zero cost the mean Sharpe across seeds should be
indistinguishable from 0, and with costs it should be negative.

Positive control: the same runs with a leak planted from outside the strategy
code (`peek`): signals see 1, 5 or 25 days of future prices. The test is only
informative if it flags the planted leaks. (Momentum trades at the close after its decision, so a 1-day
peek only shows it the price it then trades at; it should not be detectable.)

Power: with the across-seed standard deviation s of the Sharpe and n seeds, the
smallest mean Sharpe the test detects (5% two-sided, 80% power) is about
(1.96 + 0.84) s / sqrt(n); it is printed as "MDE".

Usage: python3 random_walk_test.py
(writes results/random_walk.txt; per-run Sharpes go to the untracked results/random_walk_runs.csv)
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import backtest
import strategies
from backtest import performance
from config import DEFAULT, Config
from data import simulate_ohlc
from strategies import build_strategy

N_SEEDS = 100
N_DAYS = 3000  # about 12 years of trading days
VARIANTS: dict[str, dict[str, object]] = {
    "Breakout": dict(STRATEGY="breakout"),
    "Momentum": dict(STRATEGY="momentum"),
}
CASES: list[tuple[str, float, int]] = [   # (label, cost in bp, days of peek)
    ("null, 10bp", 10, 0),
    ("null, 0bp", 0, 0),
    ("1-day peek, 10bp", 10, 1),
    ("5-day peek, 10bp", 10, 5),
    ("25-day peek, 10bp", 10, 25),   # reaches the 12-1 ranking, which skips the latest 21 days
]


@contextmanager
def peek(days: int) -> Iterator[None]:
    """Plant a look-ahead leak without touching the strategy code: the breakout
    entry signal and the momentum inputs are computed from prices `days` ahead."""
    if not days:
        yield
        return
    real_indicators, real_momentum = backtest.add_indicators, strategies.momentum_inputs

    def leaky_indicators(df: pd.DataFrame, cfg: Config, breakout_days: int | None = None) -> pd.DataFrame:
        out = real_indicators(df, cfg, breakout_days)
        out["entry_signal"] = out["entry_signal"].shift(-days, fill_value=False)
        return out

    def leaky_momentum(close: pd.Series, cfg: Config) -> tuple[pd.Series, pd.Series]:
        return real_momentum(close.shift(-days), cfg)

    with mock.patch.object(backtest, "add_indicators", leaky_indicators), \
            mock.patch.object(strategies, "momentum_inputs", leaky_momentum):
        yield


def zero_drift_data(tickers: list[str], seed: int) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    return {t: simulate_ohlc(N_DAYS, rng.uniform(0.012, 0.03), rng, drift=0.0) for t in tickers}


def run(seed: int, cfg: Config) -> dict[str, float]:
    data = zero_drift_data(list(cfg.WATCHLIST) + [cfg.BENCHMARK], seed)
    bench = data.pop(cfg.BENCHMARK)["Close"]
    bench_close = bench.loc[bench.index[cfg.SLOW_MA + 60]:]
    return performance(build_strategy(data, bench_close, bench, cfg).equity, bench_close)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["variant", "case"], sort=False)
    out = g.agg(mean_sharpe=("sharpe", "mean"), sd_sharpe=("sharpe", "std"),
                mean_cagr=("cagr", "mean"), runs=("seed", "count"))
    out["se"] = out.sd_sharpe / np.sqrt(out.runs)
    out["t_stat"] = out.mean_sharpe / out.se
    out["MDE"] = 2.8 * out.se
    return out


def main(out_dir: str = "results", n_seeds: int = N_SEEDS) -> pd.DataFrame:
    base = DEFAULT.replace(VOL_TARGET=None, CORE_WEIGHT=0.0, MARKET_FILTER=False, BREAKOUT_WINDOWS=(55,))
    rows = []
    for case, cost, peek_days in CASES:
        for name, ov in VARIANTS.items():
            cfg = base.replace(**ov, COST_BPS=cost)
            for s in range(1, n_seeds + 1):
                with peek(peek_days):
                    m = run(s, cfg)
                rows.append({"variant": name, "case": case, "seed": s, "sharpe": m["Sharpe"], "cagr": m["CAGR"]})
    df = pd.DataFrame(rows)
    summary = summarise(df)
    text = (f"Zero-drift null test: {n_seeds} seeds x {N_DAYS} days x {len(base.WATCHLIST)} stocks, "
            "OHLC from data.simulate_ohlc (overnight gap + 32-step intraday path).\n"
            "'peek' rows are the positive control: signals see 1, 5 or 25 days of future prices.\n\n"
            + summary.to_string(float_format=lambda x: f"{x:,.3f}") + "\n")
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    (out / "random_walk.txt").write_text(text)
    df.to_csv(out / "random_walk_runs.csv", index=False)
    print(text)
    return summary


if __name__ == "__main__":
    main()
