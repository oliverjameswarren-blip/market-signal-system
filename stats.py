"""
Statistics for judging backtest results: how noisy is a Sharpe ratio, is one
strategy's Sharpe really higher than another's, and how much should the best of
N tried variants be discounted.

References
  Lo (2002), "The Statistics of Sharpe Ratios", Financial Analysts Journal.
  Mertens (2002): SE of the Sharpe ratio under non-normal i.i.d. returns.
  Bailey & Lopez de Prado (2012), "The Sharpe Ratio Efficient Frontier" (PSR).
  Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio".
  Politis & Romano (1994): stationary bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649015329


def sharpe(returns: np.ndarray | pd.Series, periods: int = TRADING_DAYS) -> float:
    r = np.asarray(returns, dtype=float)
    return float(r.mean() / r.std(ddof=1) * np.sqrt(periods))


def sharpe_se(sr_per_period: float, n: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """Standard error of the per-period Sharpe estimate (Mertens 2002).
    With skew=0, kurt=3 this is Lo's i.i.d. normal result sqrt((1 + SR^2/2) / n).
    Multiply by sqrt(periods per year) for an annualised SE."""
    return float(np.sqrt((1 + 0.5 * sr_per_period**2 - skew * sr_per_period
                          + (kurt - 3) / 4 * sr_per_period**2) / n))


def annual_sharpe_se(sr_annual: float, years: float, skew: float = 0.0, kurt: float = 3.0,
                     periods: int = TRADING_DAYS) -> float:
    """Annualised Sharpe SE from an annual Sharpe and a sample length in years."""
    n = int(round(years * periods))
    return sharpe_se(sr_annual / np.sqrt(periods), n, skew, kurt) * np.sqrt(periods)


def probabilistic_sharpe(sr_per_period: float, benchmark_sr: float, n: int,
                         skew: float = 0.0, kurt: float = 3.0) -> float:
    """PSR: probability that the true per-period Sharpe exceeds benchmark_sr."""
    se = sharpe_se(sr_per_period, n, skew, kurt)
    return float(st.norm.cdf((sr_per_period - benchmark_sr) / se))


def expected_max_sharpe(n_trials: int, var_trials: float) -> float:
    """Expected maximum of n_trials Sharpe estimates when every true Sharpe is 0
    (Bailey & Lopez de Prado 2014, eq. 6), per-period units."""
    if n_trials < 2:
        return 0.0
    z1 = st.norm.ppf(1 - 1 / n_trials)
    z2 = st.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(var_trials) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(sr_per_period: float, n: int, n_trials: int, var_trials: float,
                    skew: float = 0.0, kurt: float = 3.0) -> float:
    """DSR: PSR against the Sharpe the best of n_trials would reach by luck alone."""
    return probabilistic_sharpe(sr_per_period, expected_max_sharpe(n_trials, var_trials), n, skew, kurt)


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """One resample of 0..n-1: blocks with geometric lengths (mean `mean_block`), wrapping."""
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    new_block = rng.random(n) < 1 / mean_block
    starts = rng.integers(n, size=n)
    for i in range(1, n):
        idx[i] = starts[i] if new_block[i] else (idx[i - 1] + 1) % n
    return idx


def bootstrap_sharpe_diff(a: pd.Series, b: pd.Series, n_boot: int = 2000, mean_block: float = 20,
                          seed: int = 0) -> dict[str, float]:
    """Paired stationary bootstrap of Sharpe(a) - Sharpe(b) on aligned daily returns.
    Resampling the same days for both keeps their correlation and autocorrelation.
    Returns the point estimate, a 95% percentile CI and a two-sided p-value for diff = 0."""
    df = pd.concat([a, b], axis=1, join="inner").dropna().to_numpy()
    rng = np.random.default_rng(seed)
    est = sharpe(df[:, 0]) - sharpe(df[:, 1])
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        s = df[stationary_bootstrap_indices(len(df), mean_block, rng)]
        diffs[k] = sharpe(s[:, 0]) - sharpe(s[:, 1])
    centred = diffs - diffs.mean()
    p = float(np.mean(np.abs(centred) >= abs(est)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": est, "ci_low": float(lo), "ci_high": float(hi), "p_value": p}


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj.tolist()
