"""
How much of the logged real-data results could be selection luck?

Uses only what results/experiments.csv records (annualised development-period
Sharpe ratios), so it reruns without market data:
  - Mertens/Lo standard error of each Sharpe over the 2014-21 sample
  - PSR: probability the true Sharpe exceeds 0
  - deflated Sharpe (Bailey & Lopez de Prado 2014) of the best trial, for the
    best trial overall and the best trial excluding the hindsight universe,
    across a range of effective trial counts

v0.1 did not save return series, so skew/kurtosis are taken as normal and the
correlation between trials is unknown: the DSR is reported for average pairwise
correlations of 0 to 0.9 instead of one number. Comparisons against SPY need the
paired return series and live in `main.py compare`.

Usage: python3 significance.py   (writes results/significance.txt)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

from stats import (
    TRADING_DAYS,
    annual_sharpe_se,
    deflated_sharpe,
    effective_trials,
    expected_max_sharpe,
    probabilistic_sharpe,
)

# Runs on the "today's largest companies" list (results/real_data_v1/today_largest_hindsight.txt).
# They count towards the number of trials but are not a candidate result.
HINDSIGHT_RUNS_BEFORE = pd.Timestamp("2026-10-07 22:21")


class NYSEHolidays2014to2021(AbstractHolidayCalendar):
    """NYSE full-day closures 2014-21 (Juneteenth only from 2022)."""
    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),  # no Friday close for a Saturday
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
        Holiday("Bush mourning", year=2018, month=12, day=5),
    ]


def trading_days(start: str, end: str) -> int:
    holidays = NYSEHolidays2014to2021().holidays(start, end)
    days = pd.bdate_range(start, end)
    return int((~days.isin(holidays)).sum())


DEV_DAYS = trading_days("2014-01-01", "2021-12-31")


def main(log_path: str = "results/experiments.csv", out: str = "results/significance.txt") -> pd.DataFrame:
    log = pd.read_csv(log_path)
    log["universe"] = log["settings"].str.extract(r"universe=(\w+)", expand=False).fillna("static")
    log["hindsight"] = pd.to_datetime(log["time"]) < HINDSIGHT_RUNS_BEFORE
    log.loc[log.hindsight, "universe"] = "hindsight"
    # Distinct trials: identical settings with an identical Sharpe are repeat runs, not new trials.
    trials = log.drop_duplicates(subset=["settings", "dev Sharpe"]).copy()
    n_trials = len(trials)
    years = DEV_DAYS / TRADING_DAYS
    sr_pp = trials["dev Sharpe"] / np.sqrt(TRADING_DAYS)
    var_trials = float(sr_pp.var(ddof=1))

    trials["SE"] = [annual_sharpe_se(s, years) for s in trials["dev Sharpe"]]
    trials["P(SR>0)"] = [probabilistic_sharpe(s, 0.0, DEV_DAYS) for s in sr_pp]

    candidates = {"best overall": trials, "best excl. hindsight": trials[~trials.hindsight]}
    rows = []
    for label, pool in candidates.items():
        best = pool.loc[pool["dev Sharpe"].idxmax()]
        for rho in (0.0, 0.5, 0.75, 0.9):
            n_eff = effective_trials(n_trials, rho)
            rows.append({
                "candidate": label, "trial": f"{best['name'].strip()} ({best['universe']})",
                "Sharpe": best["dev Sharpe"], "avg corr": rho, "N_eff": n_eff,
                "E[max SR | no skill]": expected_max_sharpe(n_eff, var_trials) * np.sqrt(TRADING_DAYS),
                "DSR": deflated_sharpe(best["dev Sharpe"] / np.sqrt(TRADING_DAYS), DEV_DAYS, n_eff, var_trials),
            })
    dsr = pd.DataFrame(rows)

    cols = ["time", "name", "universe", "dev Sharpe", "SE", "P(SR>0)"]
    fmt = lambda x: f"{x:.3f}"  # noqa: E731
    text = (
        f"Development period 2014-21: {DEV_DAYS} NYSE trading days ({years:.2f} years); "
        f"{n_trials} distinct logged trials (repeat runs removed)\n\n"
        + trials[cols].to_string(index=False, float_format=fmt)
        + "\n\nDeflated Sharpe of the best trial. N_eff = rho + (1 - rho) N for average pairwise\n"
        + "correlation rho between trials; v0.1 kept no return series, so rho is a range, not an estimate.\n\n"
        + dsr.to_string(index=False, float_format=fmt)
        + "\n\nThe hindsight runs stay in N (they were tried) but are not a candidate result: their\n"
        + "universe was chosen with knowledge of 2014-21 performance.\n"
    )
    Path(out).write_text(text)
    print(text)
    return trials


if __name__ == "__main__":
    main()
