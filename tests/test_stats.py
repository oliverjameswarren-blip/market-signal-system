import numpy as np
import pandas as pd
import pytest

from stats import (
    annual_sharpe_se,
    bootstrap_sharpe_diff,
    deflated_sharpe,
    expected_max_sharpe,
    holm,
    probabilistic_sharpe,
    sharpe,
    sharpe_se,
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
