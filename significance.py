"""
How much of the logged real-data results could be selection luck?

Uses only what results/experiments.csv records (annualised development-period
Sharpe ratios), so it reruns without market data:
  - Mertens/Lo standard error of each Sharpe over the 2014-21 sample
  - PSR(0): one-sided z statistic, as a probability, that the true Sharpe exceeds 0
  - each trial against SPY: Sharpe difference, information ratio, alpha t
  - deflated Sharpe (Bailey & Lopez de Prado 2014) of the best candidate trial,
    against 0 and against SPY's Sharpe, across a range of effective trial counts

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
    sharpe_diff_se,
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
SPY_SHARPE, SPY_VOL = 0.898, 0.170   # SPY over the development period, from the v0.1 result files


def vs_spy(trials: pd.DataFrame) -> pd.DataFrame:
    """Each trial against SPY, from what the log records. Correlation with SPY is
    rho = beta * sigma_SPY / sigma; the Sharpe difference uses the Jobson-Korkie/
    Memmel SE at that rho; IR = alpha / residual vol, residual vol = sigma sqrt(1 - rho^2)."""
    out = pd.DataFrame(index=trials.index)
    rho = (trials["dev Beta vs SPY"] * SPY_VOL / trials["dev Volatility"]).clip(-0.999, 0.999)
    out["rho"] = rho
    out["SR - SPY"] = trials["dev Sharpe"] - SPY_SHARPE
    out["SE diff"] = [sharpe_diff_se(s, SPY_SHARPE, r, DEV_DAYS) for s, r in zip(trials["dev Sharpe"], rho,
                                                                                 strict=True)]
    out["z"] = out["SR - SPY"] / out["SE diff"]
    out["IR"] = trials["dev Alpha (ann.)"] / (trials["dev Volatility"] * np.sqrt(1 - rho**2))
    return out


def dsr_table(trials: pd.DataFrame, col: str, n_trials: int, rhos: dict[str, float],
              hurdle: float = 0.0) -> pd.DataFrame:
    """Deflated value of the best non-hindsight trial on `col` (an annual
    Sharpe-type ratio) at several N_eff. The spread of results across trials
    (var_trials) is taken from the non-hindsight trials only. `hurdle` (annual)
    is added to the luck threshold: SPY's Sharpe is the bar a long-only book must
    clear, not 0."""
    pool = trials[~trials.hindsight]
    var_trials = float((pool[col] / np.sqrt(TRADING_DAYS)).var(ddof=1))
    best = pool.loc[pool[col].idxmax()]
    sr = best[col] / np.sqrt(TRADING_DAYS)
    rows = []
    for rho_label, rho in rhos.items():
        n_eff = effective_trials(n_trials, rho)
        luck = expected_max_sharpe(n_eff, var_trials)
        rows.append({
            "trial": f"{best['name'].strip()} ({best['universe']})", col: best[col],
            "avg corr": rho_label, "N_eff": n_eff,
            "E[max | no skill]": luck * np.sqrt(TRADING_DAYS),
            "deflated vs 0": deflated_sharpe(sr, DEV_DAYS, n_eff, var_trials),
            **({f"deflated vs {hurdle:.2f}": probabilistic_sharpe(sr, luck + hurdle / np.sqrt(TRADING_DAYS),
                                                                  DEV_DAYS)} if hurdle else {}),
        })
    return pd.DataFrame(rows)


def implied_corr_floor(sharpes: pd.Series, n_days: int) -> float:
    """Lower bound on the average correlation between trials implied by how
    tightly their Sharpes cluster. Each per-period estimate has sampling variance
    about 1/n; for trials with equal true Sharpe and average correlation rho the
    cross-trial variance is (1 - rho)/n, and differences in true Sharpe only add
    to it, so rho >= 1 - n * var."""
    v = float((sharpes / np.sqrt(TRADING_DAYS)).var(ddof=1))
    return max(0.0, 1 - n_days * v)


def main(log_path: str = "results/experiments.csv", out: str = "results/significance.txt") -> pd.DataFrame:
    log = pd.read_csv(log_path)
    log["universe"] = log["settings"].str.extract(r"universe=(\w+)", expand=False).fillna("static")
    log["hindsight"] = pd.to_datetime(log["time"]) < HINDSIGHT_RUNS_BEFORE
    log.loc[log.hindsight, "universe"] = "hindsight"
    # Distinct trials: identical settings with an identical Sharpe are repeat runs, not new trials.
    trials = log.drop_duplicates(subset=["settings", "dev Sharpe"]).copy()
    n_trials = len(trials)
    years = DEV_DAYS / TRADING_DAYS

    trials["SE"] = [annual_sharpe_se(s, years) for s in trials["dev Sharpe"]]
    trials["PSR(0)"] = [probabilistic_sharpe(s / np.sqrt(TRADING_DAYS), 0.0, DEV_DAYS) for s in trials["dev Sharpe"]]
    trials = trials.join(vs_spy(trials))
    trials["alpha t"] = trials["IR"] * np.sqrt(years)     # t of the alpha: IR x sqrt(years)

    # One-factor lower bound on the average pairwise correlation between trials:
    # corr(i, j) >= rho_i rho_j through their common SPY exposure alone.
    r = trials["rho"].to_numpy()
    pair = np.outer(r, r)[np.triu_indices(len(r), 1)]
    rho_floor = float(pair.mean())
    non_h = trials[~trials.hindsight]
    rho_spread = implied_corr_floor(non_h["dev Sharpe"], DEV_DAYS)
    rhos = {"0 (independent)": 0.0, f"{rho_floor:.2f} (SPY factor only)": rho_floor, "0.75": 0.75}

    fmt = lambda x: f"{x:.3f}"  # noqa: E731
    cols = ["time", "name", "universe", "dev Sharpe", "SE", "PSR(0)", "rho", "SR - SPY", "SE diff", "z", "IR",
            "alpha t"]
    text = (
        f"Development period 2014-21: {DEV_DAYS} NYSE trading days ({years:.2f} years); "
        f"{n_trials} distinct logged trials (repeat runs removed)\n"
        f"SPY: Sharpe {SPY_SHARPE}, vol {SPY_VOL} (results/real_data_v1/*.txt). rho = beta * vol_SPY / vol.\n\n"
        + trials[cols].to_string(index=False, float_format=fmt)
        + f"\n\nNon-hindsight trials: alpha t from {non_h['alpha t'].min():.2f} to {non_h['alpha t'].max():.2f} "
        + "(none significant; 12 correlated negative signs are not 12 pieces of evidence); "
        + f"z vs SPY from {non_h['z'].min():.2f} to {non_h['z'].max():.2f}.\n"
        + "\nHow correlated are the trials? Two lower bounds on the average pairwise correlation:\n"
        + f"  {rho_floor:.2f} from common SPY exposure alone (corr(i, j) >= rho_i rho_j)\n"
        + f"  {rho_spread:.2f} from the spread of the non-hindsight Sharpes (rho >= 1 - n var)\n"
        + "Variants of one book share far more than either, so the true N_eff is lower still.\n"
        + "\nDeflated Sharpe of the best candidate (hindsight runs excluded as candidates and from the\n"
        + "variance, but counted in N). N_eff = rho + (1 - rho) N.\n\n"
        + dsr_table(trials, "dev Sharpe", n_trials, rhos, hurdle=SPY_SHARPE).to_string(index=False, float_format=fmt)
        + "\n\nDeflated information ratio (alpha over SPY) of the best candidate:\n\n"
        + dsr_table(trials, "IR", n_trials, rhos).to_string(index=False, float_format=fmt)
        + "\n\nThe hindsight runs stay in N (they were tried) but are not a candidate result: their\n"
        + "universe was chosen with knowledge of 2014-21 performance.\n"
        + "Not counted in N: unlogged development choices (the 55-day and 12-1 windows, simulator\n"
        + "iterations). The deflated figures are therefore upper bounds.\n"
    )
    Path(out).write_text(text)
    print(text)
    return trials


if __name__ == "__main__":
    main()
