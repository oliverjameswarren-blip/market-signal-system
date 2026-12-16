"""
Null test for look-ahead: run the strategies, unchanged, on simulated prices with
zero expected return (data.simulate_ohlc, drift=0). There is no trend to find, so
a strategy that only uses past data should lose roughly its costs. A clearly
positive mean Sharpe would point to future information leaking into the code.

The test is run with costs on and with costs set to zero; at zero cost the mean
Sharpe should be indistinguishable from 0.

Usage: python3 random_walk_test.py   (writes results/random_walk.txt and results/random_walk_runs.csv)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg
from backtest import performance
from data import simulate_ohlc
from strategies import build_strategy, settings

N_SEEDS = 20
N_DAYS = 3000  # about 12 years of trading days
VARIANTS = {
    "Breakout": dict(STRATEGY="breakout", BREAKOUT_WINDOWS=[55], VOL_TARGET=None, CORE_WEIGHT=0, MARKET_FILTER=False),
    "Momentum": dict(STRATEGY="momentum", VOL_TARGET=None, CORE_WEIGHT=0),
}


def zero_drift_data(tickers: list[str], seed: int) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    return {t: simulate_ohlc(N_DAYS, rng.uniform(0.012, 0.03), rng, drift=0.0) for t in tickers}


def run(seed: int, **overrides) -> dict[str, float]:
    data = zero_drift_data(cfg.WATCHLIST + [cfg.BENCHMARK], seed)
    bench = data.pop(cfg.BENCHMARK)["Close"]
    bench_close = bench.loc[bench.index[cfg.SLOW_MA + 60]:]
    with settings(**overrides):
        equity, _ = build_strategy(data, bench_close, bench)
    return performance(equity, bench_close)


def main(out_dir: str = "results") -> pd.DataFrame:
    rows = []
    for cost in (cfg.COST_BPS, 0):
        for name, ov in VARIANTS.items():
            for s in range(1, N_SEEDS + 1):
                m = run(s, COST_BPS=cost, **ov)
                rows.append({"variant": name, "cost_bps": cost, "seed": s, "sharpe": m["Sharpe"], "cagr": m["CAGR"]})
    df = pd.DataFrame(rows)
    g = df.groupby(["variant", "cost_bps"])
    summary = g.agg(mean_sharpe=("sharpe", "mean"), sd_sharpe=("sharpe", "std"),
                    mean_cagr=("cagr", "mean"), runs=("seed", "count"))
    summary["se"] = summary.sd_sharpe / np.sqrt(summary.runs)
    summary["t_stat"] = summary.mean_sharpe / summary.se
    text = (f"Zero-drift null test: {N_SEEDS} seeds x {N_DAYS} days x {len(cfg.WATCHLIST)} stocks, "
            "OHLC from data.simulate_ohlc (overnight gap + 32-step intraday path)\n\n"
            + summary.to_string(float_format=lambda x: f"{x:,.3f}") + "\n")
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    (out / "random_walk.txt").write_text(text)
    df.to_csv(out / "random_walk_runs.csv", index=False)
    print(text)
    return summary


if __name__ == "__main__":
    main()
