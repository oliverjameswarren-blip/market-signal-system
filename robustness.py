"""
How much do the results depend on the 6th significant figure of the prices?

Yahoo's adjusted prices change by about 1e-6 between downloads. A breakout rule
with a hard threshold can flip a marginal entry on that, and one trade changes
the path after it. This reruns every variant on the saved snapshot with each bar
(open, high, low, close together) multiplied by (1 + e), e ~ N(0, NOISE^2) per
ticker and day, and reports the spread of the development-period Sharpe. One
factor per bar keeps it consistent; noising the four prices separately would
push highs up and lows down on average and bias the breakout and stop levels.

Usage: python robustness.py [--universe djia] [--runs 20]
(writes results/robustness[_djia].txt; reads the snapshot made by main.py)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from backtest import performance
from config import DEFAULT, Config
from main import VARIANTS, prepare, suffix
from reporting import RESULTS
from strategies import build_strategy

NOISE = 1e-6


def perturb(data: dict[str, pd.DataFrame], rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    out = {}
    for t, df in data.items():
        df = df.copy()
        cols = ["Open", "High", "Low", "Close"]
        df[cols] = df[cols].mul(1 + NOISE * rng.standard_normal(len(df)), axis=0)
        out[t] = df
    return out


def run(cfg: Config, runs: int, demo: bool = False) -> pd.DataFrame:
    data, bench_close, full_bench_close, member = prepare(cfg, demo, None)
    rng = np.random.default_rng(0)
    rows = []
    for k in range(runs + 1):
        d = data if k == 0 else perturb(data, rng)     # run 0 is the snapshot itself
        for name, ov in VARIANTS.items():
            eq = build_strategy(d, bench_close, full_bench_close, cfg.replace(**ov), member).equity
            dev = eq.loc[cfg.DEV_START:cfg.DEV_END]
            rows.append({"variant": name, "run": k, "sharpe": performance(dev, bench_close)["Sharpe"]})
    df = pd.DataFrame(rows)
    base = df[df.run == 0].set_index("variant").sharpe
    g = df[df.run > 0].groupby("variant", sort=False).sharpe
    return pd.DataFrame({"snapshot": base, "min": g.min(), "median": g.median(), "max": g.max(), "sd": g.std()})


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--universe", choices=["static", "djia"], default="static")
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--demo", action="store_true")
    args = p.parse_args(argv)
    cfg = DEFAULT.replace(UNIVERSE=args.universe)
    table = run(cfg, args.runs, args.demo)
    text = (f"Development-period Sharpe under price noise of {NOISE:g} (relative), {args.runs} runs, "
            f"universe={args.universe}\n\n" + table.to_string(float_format=lambda x: f"{x:.3f}") + "\n")
    print(text)
    if not args.demo:
        (RESULTS / f"robustness{suffix(cfg)}.txt").write_text(text)


if __name__ == "__main__":
    main()
