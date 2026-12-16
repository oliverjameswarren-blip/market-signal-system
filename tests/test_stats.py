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
    min_track_record,
    moments,
    newey_west_alpha,
    probabilistic_sharpe,
    sharpe,
    sharpe_diff_test,
    sharpe_se,
    sharpe_se_hac,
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


def test_hac_sharpe_se_agrees_with_iid_formula_on_iid_returns():
    r = np.random.default_rng(1).normal(0.0005, 0.01, 4000)
    sr = r.mean() / r.std()
    assert sharpe_se_hac(r) == pytest.approx(sharpe_se(sr, len(r)), rel=0.08)


def test_hac_sharpe_se_covers_autocorrelated_returns():
    # AR(1) with phi = 0.3: the i.i.d. SE is too small by about sqrt((1 + phi) / (1 - phi)) = 1.36.
    rng = np.random.default_rng(2)
    n, phi, reps = 1500, 0.3, 300
    srs, hac, iid = [], [], []
    for _ in range(reps):
        e = rng.normal(0, 0.01, n + 50)
        x = np.zeros(n + 50)
        for t in range(1, n + 50):
            x[t] = phi * x[t - 1] + e[t]
        r = x[50:] + 0.0004
        srs.append(r.mean() / r.std())
        hac.append(sharpe_se_hac(r))
        iid.append(sharpe_se(srs[-1], n))
    true_sd = np.std(srs, ddof=1)
    assert np.mean(hac) == pytest.approx(true_sd, rel=0.15)
    assert np.mean(iid) < 0.8 * true_sd


def test_paired_sharpe_test_has_the_right_size_under_the_null():
    # Two correlated series with equal true Sharpe: the 5% test should reject about 5% of the time.
    rng = np.random.default_rng(3)
    rejections = 0
    reps = 400
    for _ in range(reps):
        common = rng.normal(0, 0.01, 1000)
        a = pd.Series(0.0004 + 0.8 * common + 0.6 * rng.normal(0, 0.01, 1000))
        b = pd.Series(0.0004 + 0.8 * common + 0.6 * rng.normal(0, 0.01, 1000))
        rejections += sharpe_diff_test(a, b)["p_value"] < 0.05
    assert 0.02 < rejections / reps < 0.09


def test_newey_west_alpha_t_has_the_right_size_with_autocorrelated_errors():
    rng = np.random.default_rng(4)
    reps, n = 300, 1000
    nw, white = 0, 0
    for _ in range(reps):
        bench = rng.normal(0.0003, 0.01, n)
        e = np.convolve(rng.normal(0, 0.005, n + 4), np.ones(5) / np.sqrt(5), "valid")   # MA(4) errors
        r, b = pd.Series(0.9 * bench + e), pd.Series(bench)
        nw += abs(newey_west_alpha(r, b)["alpha_t"]) > 1.96
        white += abs(newey_west_alpha(r, b, lags=0)["alpha_t"]) > 1.96
    # Lag 0 ignores the autocorrelation and over-rejects badly; Bartlett weights at the
    # default lag get close to 5% (a little over, the usual small-sample bias).
    assert white / reps > 0.25 and nw / reps < 0.12


def test_min_track_record_matches_psr():
    sr, n_star = 0.06, min_track_record(0.06, 0.0)
    assert probabilistic_sharpe(sr, 0.0, int(np.ceil(n_star))) == pytest.approx(0.95, abs=0.002)
    assert min_track_record(0.03, 0.05) == float("inf")
