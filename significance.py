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


def dsr_table(trials: pd.DataFrame, col: str, n_trials: int, rhos: dict[str, float]) -> pd.DataFrame:
    """Deflated value of the best trial on `col` (an annual Sharpe-type ratio),
    for the best overall and the best non-hindsight trial, at several N_eff."""
    pp = trials[col] / np.sqrt(TRADING_DAYS)
    var_trials = float(pp.var(ddof=1))
    rows = []
    for label, pool in {"best overall": trials, "best excl. hindsight": trials[~trials.hindsight]}.items():
        best = pool.loc[pool[col].idxmax()]
        for rho_label, rho in rhos.items():
            n_eff = effective_trials(n_trials, rho)
            rows.append({
                "candidate": label, "trial": f"{best['name'].strip()} ({best['universe']})", col: best[col],
                "avg corr": rho_label, "N_eff": n_eff,
                "E[max | no skill]": expected_max_sharpe(n_eff, var_trials) * np.sqrt(TRADING_DAYS),
                "deflated": deflated_sharpe(best[col] / np.sqrt(TRADING_DAYS), DEV_DAYS, n_eff, var_trials),
            })
    return pd.DataFrame(rows)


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
    trials["P(SR>0)"] = [probabilistic_sharpe(s / np.sqrt(TRADING_DAYS), 0.0, DEV_DAYS) for s in trials["dev Sharpe"]]
    trials = trials.join(vs_spy(trials))

    # One-factor lower bound on the average pairwise correlation between trials:
    # corr(i, j) >= rho_i rho_j through their common SPY exposure alone.
    r = trials["rho"].to_numpy()
    pair = np.outer(r, r)[np.triu_indices(len(r), 1)]
    rho_floor = float(pair.mean())
    rhos = {"0 (independent)": 0.0, f"{rho_floor:.2f} (SPY factor only)": rho_floor, "0.75": 0.75}

    fmt = lambda x: f"{x:.3f}"  # noqa: E731
    cols = ["time", "name", "universe", "dev Sharpe", "SE", "P(SR>0)", "rho", "SR - SPY", "SE diff", "z", "IR"]
    non_h = trials[~trials.hindsight]
    text = (
        f"Development period 2014-21: {DEV_DAYS} NYSE trading days ({years:.2f} years); "
        f"{n_trials} distinct logged trials (repeat runs removed)\n"
        f"SPY: Sharpe {SPY_SHARPE}, vol {SPY_VOL} (results/real_data_v1/*.txt). rho = beta * vol_SPY / vol.\n\n"
        + trials[cols].to_string(index=False, float_format=fmt)
        + f"\n\nNon-hindsight trials: {(non_h['dev Alpha (ann.)'] < 0).sum()} of {len(non_h)} have negative alpha; "
        + f"IR range {non_h['IR'].min():.2f} to {non_h['IR'].max():.2f}; "
        + f"z vs SPY range {non_h['z'].min():.2f} to {non_h['z'].max():.2f}.\n"
        + "\nDeflated Sharpe (vs 0) of the best trial. N_eff = rho + (1 - rho) N for average pairwise\n"
        + "trial correlation rho. 'SPY factor only' is a lower bound from the trials' SPY correlations;\n"
        + "variants of one book share far more than that, so the true N_eff is lower still.\n\n"
        + dsr_table(trials, "dev Sharpe", n_trials, rhos).to_string(index=False, float_format=fmt)
        + "\n\nDeflated information ratio (alpha over SPY) of the best trial:\n\n"
        + dsr_table(trials, "IR", n_trials, rhos).to_string(index=False, float_format=fmt)
        + "\n\nThe hindsight runs stay in N (they were tried) but are not a candidate result: their\n"
        + "universe was chosen with knowledge of 2014-21 performance.\n"
    )
    Path(out).write_text(text)
    print(text)
    return trials


if __name__ == "__main__":
    main()
