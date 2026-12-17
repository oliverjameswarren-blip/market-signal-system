"""
How much of the logged real-data results could be selection luck?

Uses only what results/experiments.csv records (annualised development-period
Sharpe ratios), so it reruns without market data:
  - Mertens/Lo standard error of each Sharpe over the 2014-21 sample
  - PSR(0): one-sided z statistic, as a probability, that the true Sharpe exceeds 0
  - each trial against SPY: Sharpe difference, information ratio, alpha t
  - Holm-adjusted p-values across trials for the SPY comparisons
  - deflated Sharpe and deflated IR (Bailey & Lopez de Prado 2014) of the best
    candidate trial, under two consistent treatments of trial correlation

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
from scipy import stats as st

from stats import (
    TRADING_DAYS,
    annual_sharpe_se,
    deflated_sharpe,
    effective_trials,
    expected_max_sharpe,
    holm,
    probabilistic_sharpe,
    sharpe_diff_se,
)

# Runs on the "today's largest companies" list (results/real_data_v1/today_largest_hindsight.txt).
# They count towards the number of trials but are not a candidate result.
HINDSIGHT_RUNS_BEFORE = pd.Timestamp("2026-10-07 22:21")


DEV_DAYS = 2015                      # NYSE trading days, 2 Jan 2014 to 31 Dec 2021 (SPY bars in that window)
SPY_SHARPE, SPY_VOL = 0.898, 0.170   # SPY over the development period (results/real_compare_static.txt)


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


def dsr_table(trials: pd.DataFrame, col: str, n_trials: int, rho_floor: float) -> pd.DataFrame:
    """Deflated value of the best non-hindsight trial on `col` (an annual
    Sharpe-type ratio). Two consistent ways to set the luck threshold:
      - all N trials, with the variance of results across the candidate trials
        (Bailey & Lopez de Prado as published; correlation between trials already
        shrinks that variance, so N is not reduced as well);
      - N_eff = rho + (1 - rho) N trials, with the sampling variance 1/n of a
        single Sharpe estimate under the null.
    Using N_eff and the cross-trial variance together would correct twice."""
    pool = trials[~trials.hindsight & trials.current]
    best = pool.loc[pool[col].idxmax()]
    sr = best[col] / np.sqrt(TRADING_DAYS)
    settings = [(f"N = {n_trials}, cross-trial variance", float(n_trials),
                 float((pool[col] / np.sqrt(TRADING_DAYS)).var(ddof=1)))]
    for rho, label in ((rho_floor, f"N_eff at rho = {rho_floor:.2f} (SPY factor)"), (0.75, "N_eff at rho = 0.75")):
        settings.append((label + ", var 1/n", effective_trials(n_trials, rho), 1 / DEV_DAYS))
    rows = []
    for label, n, var in settings:
        luck = expected_max_sharpe(n, var)
        rows.append({"trial": f"{best['name'].strip()} ({best['universe']})", col: best[col],
                     "method": label, "N": n, "E[max | no skill]": luck * np.sqrt(TRADING_DAYS),
                     "deflated": deflated_sharpe(sr, DEV_DAYS, n, var)})
    return pd.DataFrame(rows)


def main(log_path: str = "results/experiments.csv", out: str = "results/significance.txt") -> pd.DataFrame:
    log = pd.read_csv(log_path)
    log["universe"] = log["settings"].str.extract(r"universe=(\w+)", expand=False).fillna("static")
    log["hindsight"] = pd.to_datetime(log["time"]) < HINDSIGHT_RUNS_BEFORE
    log.loc[log.hindsight, "universe"] = "hindsight"
    # A trial is a configuration under a given commit: reruns of the same settings on the
    # same code collapse (the latest stands), a code change makes a new trial. v0.1 runs
    # logged no commit. Only the latest commit's runs are candidates; the rest were tried,
    # so they count in N.
    log["code"] = log["git"].fillna("v0.1") if "git" in log else "v0.1"
    log.loc[log["code"].isin(["n/a", ""]), "code"] = "v0.1"
    log["current"] = log["code"] == log["code"].iloc[-1]
    names = log[log["name"] != "backtest"].groupby("settings")["name"].last()
    log["name"] = log["settings"].map(names).fillna(log["name"])
    trials = log.drop_duplicates(subset=["settings", "hindsight", "code"], keep="last").copy()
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
    non_h = trials[~trials.hindsight & trials.current].copy()
    non_h["p z"] = 2 * st.norm.sf(non_h["z"].abs())
    non_h["p alpha"] = 2 * st.norm.sf(non_h["alpha t"].abs())
    holm_z, holm_a = min(holm(non_h["p z"].tolist())), min(holm(non_h["p alpha"].tolist()))

    fmt = lambda x: f"{x:.3f}"  # noqa: E731
    cols = ["time", "name", "universe", "dev Sharpe", "SE", "PSR(0)", "rho", "SR - SPY", "SE diff", "z", "IR",
            "alpha t"]
    text = (
        f"Development period 2014-21: {DEV_DAYS} NYSE trading days ({years:.2f} years); "
        f"{n_trials} distinct logged trials (repeat runs removed)\n"
        f"SPY: Sharpe {SPY_SHARPE}, vol {SPY_VOL} (results/real_compare_static.txt). rho = beta * vol_SPY / vol.\n\n"
        + trials[cols].to_string(index=False, float_format=fmt)
        + f"\n\nLatest-commit trials ({len(non_h)}):\n"
        + f"  z vs SPY from {non_h['z'].min():.2f} to {non_h['z'].max():.2f}; "
        + f"{(non_h['p z'] < 0.05).sum()} below -1.96 unadjusted; smallest Holm-adjusted p = {holm_z:.3f}\n"
        + f"  alpha t from {non_h['alpha t'].min():.2f} to {non_h['alpha t'].max():.2f}; "
        + f"smallest Holm-adjusted p = {holm_a:.3f}\n"
        + f"Holm controls the chance of any false rejection across the {len(non_h)} trials; it ignores their\n"
        + "dependence, so it is conservative.\n"
        + f"\nTrial correlation: {rho_floor:.2f} is a one-factor bound from common SPY exposure\n"
        + "(corr(i, j) >= rho_i rho_j if residual correlations are non-negative). Variants of one\n"
        + "book share far more, so N_eff is probably lower.\n"
        + f"Power: the SE of a Sharpe difference vs SPY is about {non_h['SE diff'].median():.2f}, so the\n"
        + f"smallest difference detected with 80% power at 5% is about {2.8 * non_h['SE diff'].median():.2f}.\n"
        + "\nDeflated Sharpe of the best candidate (hindsight and v0.1-code runs counted in N,\n"
        + "not candidates; 0.95 would be significant at 5%):\n\n"
        + dsr_table(trials, "dev Sharpe", n_trials, rho_floor).to_string(index=False, float_format=fmt)
        + "\n\nDeflated information ratio (alpha over SPY, so SPY is the bar) of the best candidate:\n\n"
        + dsr_table(trials, "IR", n_trials, rho_floor).to_string(index=False, float_format=fmt)
        + "\n\nThe hindsight runs stay in N (they were tried) but are not a candidate result: their\n"
        + "universe was chosen with knowledge of 2014-21 performance.\n"
        + "Not counted in N: unlogged development choices (the 55-day and 12-1 windows, simulator\n"
        + "iterations). Counting them would lower every deflated figure.\n"
    )
    Path(out).write_text(text)
    print(text)
    return trials


if __name__ == "__main__":
    main()
