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
  Jobson & Korkie (1981), Memmel (2003): test of two correlated Sharpe ratios.
  Newey & West (1987): HAC standard errors.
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


def sharpe_se_hac(returns: np.ndarray | pd.Series, lags: int | None = None) -> float:
    """SE of the per-period Sharpe without assuming i.i.d. returns: delta method
    on (mean, mean square) with a Newey-West covariance (Lo 2002, section 4).
    Serial correlation in a slowly rebalanced book widens it; the i.i.d. formula
    above does not see that."""
    r = np.asarray(returns, dtype=float)
    n = len(r)
    mu, m2 = r.mean(), (r**2).mean()
    sd = np.sqrt(m2 - mu**2)
    u = np.column_stack([r - mu, r**2 - m2])
    L = int(np.floor(4 * (n / 100) ** (2 / 9))) if lags is None else lags
    S = u.T @ u / n
    for k in range(1, L + 1):
        g = u[k:].T @ u[:-k] / n
        S += (1 - k / (L + 1)) * (g + g.T)
    grad = np.array([m2 / sd**3, -mu / (2 * sd**3)])
    return float(np.sqrt(grad @ S @ grad / n))


def probabilistic_sharpe(sr_per_period: float, benchmark_sr: float, n: int,
                         skew: float = 0.0, kurt: float = 3.0) -> float:
    """PSR: probability-style statistic that the true per-period Sharpe exceeds
    benchmark_sr (a one-sided z test, not a posterior). Uses n - 1 as in Bailey &
    Lopez de Prado (2012)."""
    se = sharpe_se(sr_per_period, n - 1, skew, kurt)
    return float(st.norm.cdf((sr_per_period - benchmark_sr) / se))


def min_track_record(sr_per_period: float, benchmark_sr: float, skew: float = 0.0, kurt: float = 3.0,
                     confidence: float = 0.95) -> float:
    """Minimum track record length (in periods) for PSR(benchmark_sr) to reach
    `confidence` (Bailey & Lopez de Prado 2012). inf if SR <= benchmark."""
    if sr_per_period <= benchmark_sr:
        return float("inf")
    z = st.norm.ppf(confidence)
    v = 1 - skew * sr_per_period + (kurt - 1) / 4 * sr_per_period**2
    return float(1 + v * (z / (sr_per_period - benchmark_sr)) ** 2)


def expected_max_sharpe(n_trials: float, var_trials: float) -> float:
    """Expected maximum of n_trials Sharpe estimates when every true Sharpe is 0
    (Bailey & Lopez de Prado 2014, eq. 6), per-period units."""
    if n_trials < 2:
        return 0.0
    z1 = st.norm.ppf(1 - 1 / n_trials)
    z2 = st.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(var_trials) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(sr_per_period: float, n: int, n_trials: float, var_trials: float,
                    skew: float = 0.0, kurt: float = 3.0) -> float:
    """DSR: PSR against the Sharpe the best of n_trials would reach by luck alone."""
    return probabilistic_sharpe(sr_per_period, expected_max_sharpe(n_trials, var_trials), n, skew, kurt)


def moments(returns: np.ndarray | pd.Series) -> tuple[float, float]:
    """Sample skewness and raw (non-excess) kurtosis, as used by sharpe_se."""
    r = np.asarray(returns, dtype=float)
    return float(st.skew(r)), float(st.kurtosis(r, fisher=False))


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator,
                                 n_boot: int = 1) -> np.ndarray:
    """n_boot resamples of 0..n-1, shape (n_boot, n): blocks start at uniform
    random positions, have geometric lengths with mean `mean_block`, and wrap."""
    new_block = rng.random((n_boot, n)) < 1 / mean_block
    new_block[:, 0] = True
    block_id = np.cumsum(new_block, axis=1) - 1                    # block number of each position
    pos = np.arange(n)
    start_pos = np.maximum.accumulate(np.where(new_block, pos, 0), axis=1)
    starts = rng.integers(n, size=(n_boot, n))                     # one start per possible block
    return (np.take_along_axis(starts, block_id, axis=1) + pos - start_pos) % n


def _sharpe_rows(x: np.ndarray) -> np.ndarray:
    """Annualised Sharpe of each row; 0 for a row with no variance (all cash)."""
    sd = x.std(axis=1, ddof=1)
    return np.divide(x.mean(axis=1), sd, out=np.zeros(len(x)), where=sd > 0) * np.sqrt(TRADING_DAYS)


def bootstrap_sharpe_diff(a: pd.Series, b: pd.Series, n_boot: int = 2000, mean_block: float = 20,
                          seed: int = 0) -> dict[str, float]:
    """Paired stationary bootstrap of Sharpe(a) - Sharpe(b) on aligned daily returns.
    Resampling the same days for both keeps their correlation and autocorrelation.
    p-value: two-sided, from the bootstrap distribution centred on its mean, with
    the (1 + count) / (1 + B) correction so it is never exactly 0."""
    df = pd.concat([a, b], axis=1, join="inner").dropna().to_numpy()
    rng = np.random.default_rng(seed)
    est = sharpe(df[:, 0]) - sharpe(df[:, 1])
    idx = stationary_bootstrap_indices(len(df), mean_block, rng, n_boot)
    diffs = _sharpe_rows(df[idx, 0]) - _sharpe_rows(df[idx, 1])
    count = np.sum(np.abs(diffs - diffs.mean()) >= abs(est))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": est, "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float((1 + count) / (1 + n_boot))}


def sharpe_diff_se(sr_a: float, sr_b: float, rho: float, n: int, periods: int = TRADING_DAYS) -> float:
    """Annualised SE of SR_a - SR_b for annual Sharpes from n correlated i.i.d.
    normal observations (Jobson-Korkie with Memmel's correction)."""
    a, b = sr_a / np.sqrt(periods), sr_b / np.sqrt(periods)
    return float(np.sqrt((2 - 2 * rho + 0.5 * (a**2 + b**2 - 2 * a * b * rho**2)) / n * periods))


def sharpe_diff_test(a: pd.Series, b: pd.Series) -> dict[str, float]:
    """Jobson-Korkie test with Memmel's correction for H0: SR_a = SR_b, assuming
    i.i.d. normal returns. An analytic cross-check on the bootstrap: the variance
    of the difference shrinks as the two return series become more correlated."""
    df = pd.concat([a, b], axis=1, join="inner").dropna().to_numpy()
    sr_a, sr_b = sharpe(df[:, 0]), sharpe(df[:, 1])
    rho = float(np.corrcoef(df[:, 0], df[:, 1])[0, 1])
    se = sharpe_diff_se(sr_a, sr_b, rho, len(df))
    z = (sr_a - sr_b) / se
    return {"diff": sr_a - sr_b, "se": se, "z": z, "p_value": float(2 * st.norm.sf(abs(z))), "rho": rho}


def ols_newey_west(y: np.ndarray, X: np.ndarray, lags: int | None = None) -> dict[str, np.ndarray | int]:
    """OLS of y on X (X should include a constant column) with Newey-West
    (Bartlett kernel) standard errors. Lags default to the Newey-West (1994)
    rule floor(4 (n/100)^(2/9))."""
    y, X = np.asarray(y, dtype=float), np.asarray(X, dtype=float)
    n = len(y)
    XtX_inv = np.linalg.inv(X.T @ X)
    coef = XtX_inv @ X.T @ y
    u = (y - X @ coef)[:, None] * X
    L = int(np.floor(4 * (n / 100) ** (2 / 9))) if lags is None else lags
    S = u.T @ u
    for k in range(1, L + 1):
        g = u[k:].T @ u[:-k]
        S += (1 - k / (L + 1)) * (g + g.T)
    se = np.sqrt(np.diag(XtX_inv @ S @ XtX_inv))
    return {"coef": coef, "se": se, "t": coef / se, "lags": L}


def newey_west_alpha(r: pd.Series, bench: pd.Series, lags: int | None = None) -> dict[str, float]:
    """OLS of daily returns on the benchmark, r = a + b * bench + e, with
    Newey-West standard errors (see `ols_newey_west`). Alpha is annualised (x252)."""
    df = pd.concat([r, bench], axis=1, join="inner").dropna().to_numpy()
    fit = ols_newey_west(df[:, 0], np.column_stack([np.ones(len(df)), df[:, 1]]), lags)
    coef, se = fit["coef"], fit["se"]
    return {"alpha_ann": float(coef[0] * TRADING_DAYS), "alpha_t": float(coef[0] / se[0]),
            "beta": float(coef[1]), "beta_se": float(se[1]), "lags": fit["lags"]}


def effective_trials(n_trials: int, mean_corr: float) -> float:
    """Effective number of independent trials for N trials with average pairwise
    correlation rho: N_eff = rho + (1 - rho) N (1 at rho = 1, N at rho = 0)."""
    return float(mean_corr + (1 - mean_corr) * n_trials)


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
