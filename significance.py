"""
How much of the logged real-data results could be luck?

Uses only what results/experiments.csv records (annualised development-period
Sharpe ratios), so it can be rerun without market data:
  - Lo (2002) standard error of each Sharpe over the 2014-21 sample
  - probability the true Sharpe exceeds 0, and exceeds SPY's 0.90
  - deflated Sharpe of the best logged variant, treating every distinct logged
    configuration as a trial (Bailey & Lopez de Prado 2014)
Return series weren't saved by v1, so skew/kurtosis are taken as normal and the
comparison with SPY ignores their correlation (a paired bootstrap on the return
series is in `main.py compare`).

Usage: python3 significance.py   (writes results/significance.txt)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stats import TRADING_DAYS, annual_sharpe_se, deflated_sharpe, expected_max_sharpe, probabilistic_sharpe

DEV_DAYS = len(pd.bdate_range("2014-01-02", "2021-12-31")) - 70   # ~US trading days in 2014-21
SPY_SHARPE = 0.898


def main(log_path: str = "results/experiments.csv", out: str = "results/significance.txt") -> pd.DataFrame:
    log = pd.read_csv(log_path)
    log["universe"] = log["settings"].str.extract(r"universe=(\w+)", expand=False).fillna("static")
    # Distinct trials: identical settings with an identical Sharpe are repeat runs, not new trials.
    trials = log.drop_duplicates(subset=["settings", "dev Sharpe"]).copy()
    n_trials = len(trials)
    years = DEV_DAYS / TRADING_DAYS
    sr_pp = trials["dev Sharpe"] / np.sqrt(TRADING_DAYS)
    var_trials = float(sr_pp.var(ddof=1))

    trials["SE"] = [annual_sharpe_se(s, years) for s in trials["dev Sharpe"]]
    trials["P(SR>0)"] = [probabilistic_sharpe(s, 0.0, DEV_DAYS) for s in sr_pp]
    trials["P(SR>SPY)"] = [probabilistic_sharpe(s, SPY_SHARPE / np.sqrt(TRADING_DAYS), DEV_DAYS) for s in sr_pp]
    best = trials.loc[trials["dev Sharpe"].idxmax()]
    e_max = expected_max_sharpe(n_trials, var_trials) * np.sqrt(TRADING_DAYS)
    dsr = deflated_sharpe(best["dev Sharpe"] / np.sqrt(TRADING_DAYS), DEV_DAYS, n_trials, var_trials)

    cols = ["time", "name", "universe", "dev Sharpe", "SE", "P(SR>0)", "P(SR>SPY)"]
    text = (
        f"Development period 2014-21, {DEV_DAYS} trading days ({years:.1f} years); "
        f"{n_trials} distinct logged trials (repeat runs removed)\n\n"
        + trials[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}")
        + f"\n\nBest logged Sharpe: {best['dev Sharpe']:.3f} "
        + f"({best['name'].strip()}, {best['universe']}, run {best['time']})"
        + f"\nExpected best of {n_trials} trials with zero true Sharpe: {e_max:.3f}"
        + f"\nDeflated Sharpe ratio (probability the best is genuinely > 0 after selection): {dsr:.3f}\n"
        + "\nNote: the hindsight-list runs (static universe, 7 Oct) are trials too, even though the"
        + "\nlist itself was later abandoned; leaving them out would understate the search.\n"
    )
    Path(out).write_text(text)
    print(text)
    return trials


if __name__ == "__main__":
    main()
