import numpy as np
import pandas as pd
import pytest

from stats import (
    annual_sharpe_se,
    bootstrap_sharpe_diff,
    deflated_sharpe,
    effective_trials,
    expected_max_sharpe,
    holm,
    moments,
    newey_west_alpha,
    probabilistic_sharpe,
    sharpe,
    sharpe_diff_test,
    sharpe_se,
    stationary_bootstrap_indices,
)


def test_sharpe_se_matches_monte_carlo():
    rng = np.random.default_rng(0)
    n, sr = 500, 0.1
    est = [r.mean() / r.std(ddof=1) for r in rng.normal(sr, 1.0, (4000, n))]
    assert np.std(est) == pytest.approx(sharpe_se(sr, n), rel=0.05)


def test_eight_year_sharpe_is_noisy():
    # An 8-year annual Sharpe of 0.9 has a standard error of about 0.35.
    assert annual_sharpe_se(0.9, 8.0) == pytest.approx(0.354, abs=0.005)


def test_negative_skew_and_fat_tails_widen_the_se():
    assert sharpe_se(0.1, 1000, skew=-1, kurt=6) > sharpe_se(0.1, 1000)


def test_psr_is_half_at_the_benchmark():
    assert probabilistic_sharpe(0.05, 0.05, 1000) == pytest.approx(0.5)


def test_deflation_grows_with_trials():
    e = [expected_max_sharpe(n, 0.003) for n in (2, 10, 100)]
    assert e[0] < e[1] < e[2]
    assert deflated_sharpe(0.06, 2000, 100, 0.003) < deflated_sharpe(0.06, 2000, 2, 0.003)


def test_bootstrap_diff_of_identical_series_is_zero():
    r = pd.Series(np.random.default_rng(2).normal(0, 0.01, 500))
    out = bootstrap_sharpe_diff(r, r, n_boot=200)
    assert out["diff"] == 0 and out["ci_low"] == 0 and out["ci_high"] == 0


def test_bootstrap_detects_a_large_difference():
    rng = np.random.default_rng(3)
    common = rng.normal(0, 0.01, 2500)
    a = pd.Series(common + 0.002 + rng.normal(0, 0.002, 2500))
    b = pd.Series(common)
    assert bootstrap_sharpe_diff(a, b, n_boot=500)["p_value"] < 0.01


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_sharpe_annualisation():
    r = np.array([0.01, -0.005, 0.002, 0.003])
    assert sharpe(r, periods=1) == pytest.approx(r.mean() / r.std(ddof=1))


def test_bootstrap_indices_are_blocks_of_the_right_mean_length():
    idx = stationary_bootstrap_indices(5000, 20, np.random.default_rng(0), n_boot=4)
    assert idx.shape == (4, 5000) and idx.min() >= 0 and idx.max() < 5000
    breaks = (np.diff(idx, axis=1) % 5000 != 1).mean()
    assert breaks == pytest.approx(1 / 20, rel=0.15)


def test_bootstrap_p_value_is_never_zero():
    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(0.01, 0.01, 1000))
    b = pd.Series(rng.normal(-0.01, 0.01, 1000))
    assert bootstrap_sharpe_diff(a, b, n_boot=199)["p_value"] == pytest.approx(1 / 200)


def test_jobson_korkie_memmel_shrinks_with_correlation():
    rng = np.random.default_rng(2)
    common = rng.normal(0.0005, 0.01, 2000)
    a = pd.Series(common + rng.normal(0, 0.002, 2000))
    b = pd.Series(common + rng.normal(0, 0.002, 2000))
    c = pd.Series(rng.normal(0.0005, 0.01, 2000))
    assert sharpe_diff_test(a, b)["se"] < 0.3 * sharpe_diff_test(a, c)["se"]
    # Independent series: var(diff) ~ 2 (1 + SR^2/2) / n, i.e. sqrt(2) x a single Sharpe SE
    single = sharpe_se(0.05, 2000) * np.sqrt(252)
    assert sharpe_diff_test(a, c)["se"] == pytest.approx(np.sqrt(2) * single, rel=0.05)


def test_newey_west_alpha_recovers_known_regression():
    rng = np.random.default_rng(3)
    m = rng.normal(0.0004, 0.01, 4000)
    r = 0.0002 + 0.6 * m + rng.normal(0, 0.005, 4000)
    out = newey_west_alpha(pd.Series(r), pd.Series(m))
    assert out["beta"] == pytest.approx(0.6, abs=0.02)
    assert out["alpha_ann"] == pytest.approx(0.0002 * 252, abs=3 * 0.005 / np.sqrt(4000) * 252)
    assert out["lags"] == int(4 * (4000 / 100) ** (2 / 9))


def test_newey_west_widens_the_se_under_autocorrelation():
    rng = np.random.default_rng(4)
    e = np.convolve(rng.normal(0, 0.01, 4020), np.ones(20) / np.sqrt(20), "valid")[:4000]  # MA(19) noise
    m = pd.Series(rng.normal(0, 0.01, 4000))
    r = pd.Series(0.0001 + e)
    t_hac = newey_west_alpha(r, m, lags=40)["alpha_t"]
    t_ols = newey_west_alpha(r, m, lags=0)["alpha_t"]
    assert abs(t_hac) < 0.5 * abs(t_ols)


def test_effective_trials_limits():
    assert effective_trials(19, 0.0) == 19 and effective_trials(19, 1.0) == 1


def test_moments_of_a_normal_sample():
    s, k = moments(np.random.default_rng(5).normal(size=200_000))
    assert abs(s) < 0.02 and k == pytest.approx(3.0, abs=0.05)
