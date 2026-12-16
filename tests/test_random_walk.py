"""The null-test simulator must have zero expected price change.

exp of a zero-mean normal walk drifts up by about sigma^2/2 a day, which once made momentum
look profitable on 'random' data. The log-return mean is therefore set to -sigma^2/2."""
import numpy as np

from random_walk_test import zero_drift_data


def test_simulated_prices_have_zero_expected_return():
    data = zero_drift_data([f"S{i}" for i in range(40)], seed=11)
    gross = np.concatenate([(df["Close"] / df["Close"].shift(1)).dropna().to_numpy() for df in data.values()])
    se = gross.std() / np.sqrt(len(gross))
    assert abs(gross.mean() - 1) < 4 * se


def test_naive_simulation_would_drift():
    rng = np.random.default_rng(0)
    vol = 0.03
    naive = np.exp(rng.normal(0, vol, 200_000))
    assert naive.mean() - 1 > 0.5 * vol ** 2 / 2   # the bug the test above guards against
