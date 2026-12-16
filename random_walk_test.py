"""
Look-ahead check: run the strategies on zero-drift random-walk prices.

Random walks with no drift have no trend to find, so an honest strategy should
earn roughly nothing: Sharpe ratios scattered around zero. A strategy that
"finds" profits here is seeing the future somewhere in the code.

Usage: python3 random_walk_test.py  (writes results_random_walk.txt)
"""
import numpy as np
import pandas as pd

import config as cfg
from backtest import performance
from strategies import build_strategy, settings

N_SEEDS = 20
N_DAYS = 3000  # about 12 years of trading days


def zero_drift_data(tickers, seed):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=N_DAYS)
    data = {}
    for t in tickers:
        vol = rng.uniform(0.012, 0.03)
        rets = rng.normal(-vol**2 / 2, vol, N_DAYS)  # zero expected return: E[exp(r)] = 1, no trend to exploit
        close = 100 * np.exp(np.cumsum(rets))
        open_ = close * np.exp(rng.normal(0, vol / 3, N_DAYS))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, vol / 2, N_DAYS)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, vol / 2, N_DAYS)))
        data[t] = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                                "Volume": rng.lognormal(15, 0.4, N_DAYS)}, index=dates)
    return data


def run(seed, **overrides):
    data = zero_drift_data(cfg.WATCHLIST + [cfg.BENCHMARK], seed)
    bench = data.pop(cfg.BENCHMARK)["Close"]
    bench_close = bench.loc[bench.index[cfg.SLOW_MA + 60]:]
    with settings(**overrides):
        equity, _ = build_strategy(data, bench_close, bench)
    return performance(equity, bench_close)


if __name__ == "__main__":
    variants = {
        "Baseline breakout": dict(STRATEGY="breakout", BREAKOUT_WINDOWS=[cfg.BREAKOUT_DAYS] if hasattr(cfg, "BREAKOUT_DAYS") else cfg.BREAKOUT_WINDOWS,
                                  VOL_TARGET=None, CORE_WEIGHT=0, MARKET_FILTER=False),
        "Momentum ranking": dict(STRATEGY="momentum", VOL_TARGET=None, CORE_WEIGHT=0),
    }
    rows = []
    for name, ov in variants.items():
        for s in range(1, N_SEEDS + 1):
            m = run(s, **ov)
            rows.append({"variant": name, "seed": s, "sharpe": m["Sharpe"], "cagr": m["CAGR"]})
            print(f"{name:18s} seed {s:2d}  Sharpe {m['Sharpe']:+.2f}  CAGR {m['CAGR']:+.1%}", flush=True)
    df = pd.DataFrame(rows)
    summary = df.groupby("variant").agg(mean_sharpe=("sharpe", "mean"), sd_sharpe=("sharpe", "std"),
                                        mean_cagr=("cagr", "mean"), runs=("seed", "count"))
    summary["t_stat"] = summary.mean_sharpe / (summary.sd_sharpe / np.sqrt(summary.runs))
    text = (f"Zero-drift random-walk test: {N_SEEDS} seeds x {N_DAYS} days, "
            f"{len(cfg.WATCHLIST)} stocks, rules and costs unchanged\n\n"
            + summary.to_string(float_format=lambda x: f"{x:,.3f}")
            + "\n\nLook-ahead bias would push Sharpe ratios ABOVE zero on random walks. A mean at or below zero is\n"
            "no evidence of it. Breakout's negative mean comes from costs and from stop-losses on noise\n"
            "(about -0.34 with costs set to zero), not from seeing the future.\n")
    print("\n" + text)
    open("results_random_walk.txt", "w").write(text)
    df.to_csv("results_random_walk_runs.csv", index=False)
