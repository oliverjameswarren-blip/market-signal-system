"""Output side of the CLI: tables, charts, the experiment log and its provenance fields."""
from __future__ import annotations

import hashlib
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from config import Config

RESULTS = Path(__file__).resolve().parent / "results"
EXPERIMENT_LOG = RESULTS / "experiments.csv"


def print_table(title: str, rows: dict | pd.DataFrame) -> None:
    print(f"\n{title}")
    print(pd.DataFrame(rows).to_string(float_format=lambda x: f"{x:,.3f}"))


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "n/a"


def data_hash(data: dict[str, pd.DataFrame], bench_close: pd.Series) -> str:
    """Hash of every OHLC value used (stops read Open/Low, not just Close)."""
    h = hashlib.sha1()
    for t in sorted(data):
        h.update(t.encode())
        h.update(np.ascontiguousarray(data[t][["Open", "High", "Low", "Close"]].to_numpy()).tobytes())
    h.update(np.ascontiguousarray(bench_close.to_numpy()).tobytes())
    return h.hexdigest()[:10]


def log_experiment(name: str, cfg: Config, tickers: list[str], dev_metrics: dict[str, float],
                   saw_holdout: bool, dhash: str, path: Path = EXPERIMENT_LOG) -> int:
    """Append one row per evaluated variant. The trial count feeds the deflated
    Sharpe in significance.py, so every real-data run is logged and never edited."""
    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "name": name,
           "settings": cfg.describe(), "tickers": " ".join(tickers),
           "git": git_sha(), "data_hash": dhash, "saw_holdout": saw_holdout,
           **{f"dev {k}": round(float(v), 4) for k, v in dev_metrics.items()}}
    path.parent.mkdir(exist_ok=True)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)
    return len(old) + 1


def save_returns(curves: dict[str, pd.Series], path: Path) -> None:
    """Daily returns of every variant, so the paired tests can be rerun offline."""
    path.parent.mkdir(exist_ok=True)
    pd.DataFrame({k: v.pct_change() for k, v in curves.items()}).iloc[1:].to_csv(path, float_format="%.8g")


def plot(curves: dict[str, pd.Series], filename: str, holdout_start: str | None = None) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed - skipping chart)")
        return
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    for name, eq in curves.items():
        style = {"color": "black", "lw": 2} if "SPY" in name else {}
        ax1.plot(eq, label=name, **style)
        ax2.plot(eq / eq.cummax() - 1, **style)
    if holdout_start:
        ax1.axvline(pd.Timestamp(holdout_start), color="grey", ls="--", label="Holdout starts")
    ax1.set_ylabel("Portfolio value ($)")
    ax1.legend(fontsize=8)
    ax1.set_title("Equity curve")
    ax2.set_ylabel("Drawdown")
    fig.tight_layout()
    fig.savefig(filename, dpi=120)
    plt.close(fig)
    print(f"Saved chart to {filename}")
