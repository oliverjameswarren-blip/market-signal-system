"""Equity-curve figure for the README, built from the saved daily returns.

Reads results/dev_returns.csv (2014 list) and results/dev_returns_djia.csv
(point-in-time Dow), both written by `python main.py compare`, so it needs no
price data and no network.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
SERIES = [  # (file, column, label, style)
    ("dev_returns.csv", "SPY", "SPY", dict(color="black", lw=1.6)),
    ("dev_returns.csv", "4. Momentum ranking", "Momentum, 2014 list", dict(color="C0")),
    ("dev_returns_djia.csv", "4. Momentum ranking", "Momentum, point-in-time Dow", dict(color="C0", ls="--")),
    ("dev_returns.csv", "1. Original breakout", "Breakout, 2014 list", dict(color="C3")),
    ("dev_returns_djia.csv", "1. Original breakout", "Breakout, point-in-time Dow", dict(color="C3", ls="--")),
]


def main(out: Path = ROOT / "docs" / "equity.png") -> None:
    frames = {f: pd.read_csv(ROOT / "results" / f, index_col=0, parse_dates=True)
              for f in {s[0] for s in SERIES}}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for f, col, label, style in SERIES:
        r = frames[f][col].fillna(0.0)
        ax.plot((1 + r).cumprod(), label=label, **style)
    ax.set_yscale("log")
    ax.set_yticks([0.8, 1, 1.5, 2, 3])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("growth of $1 (log scale)")
    ax.set_title("Development period 2014-21, 10 bp per side")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
