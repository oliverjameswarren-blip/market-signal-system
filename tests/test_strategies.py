import numpy as np
import pandas as pd
import pytest

import config as cfg
from data import make_demo_data
from strategies import apply_vol_target, drifting_portfolio, momentum_rotation, settings


def _reference_drift(targets, returns, cost_bps):
    """Independent implementation tracking dollar holdings instead of weights."""
    cash, hold = 1.0, np.zeros(returns.shape[1])
    values = []
    for d, r in returns.iterrows():
        hold = hold * (1 + r.to_numpy())
        nav = cash + hold.sum()
        if d in targets.index:
            traded = np.abs(targets.loc[d].to_numpy() * nav - hold).sum()
            nav -= traded * cost_bps / 10_000          # pay costs, then size to target
            hold = targets.loc[d].to_numpy() * nav
            cash = nav - hold.sum()
        values.append(cash + hold.sum())
    return pd.Series(values, index=returns.index)


def test_drifting_portfolio_matches_dollar_accounting():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=300)
    returns = pd.DataFrame(rng.normal(0.0005, 0.02, (300, 4)), index=idx, columns=list("ABCD"))
    targets = pd.DataFrame(rng.dirichlet(np.ones(5), 12)[:, :4], index=idx[::25], columns=list("ABCD"))
    port, turnover, _ = drifting_portfolio(targets, returns, cost_bps=10)
    ours = (1 + port).cumprod()
    ref = _reference_drift(targets, returns, 10)
    assert np.allclose(ours.to_numpy(), ref.to_numpy(), rtol=1e-10)
    assert turnover.iloc[0] == pytest.approx(targets.iloc[0].sum())


def test_weights_drift_between_rebalances():
    idx = pd.bdate_range("2020-01-01", periods=3)
    returns = pd.DataFrame({"A": [0.0, 1.0, 0.0], "B": [0.0, 0.0, 0.0]}, index=idx)
    targets = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=idx[:1])
    _, _, gross = drifting_portfolio(targets, returns, 0)
    assert gross.iloc[-1] == pytest.approx(1.0)       # fully invested, no cash appears
    port, _, _ = drifting_portfolio(targets, returns, 0)
    assert port.iloc[1] == pytest.approx(0.5)         # A doubles at 50% weight


def test_nan_target_keeps_drifted_weight():
    idx = pd.bdate_range("2020-01-01", periods=3)
    returns = pd.DataFrame({"A": [0.0, 0.1, 0.0], "B": [0.0, -0.1, 0.0]}, index=idx)
    targets = pd.DataFrame({"A": [0.5, np.nan], "B": [0.5, 0.0]}, index=idx[[0, 1]])
    _, turnover, gross = drifting_portfolio(targets, returns, 0)
    assert turnover.iloc[1] == pytest.approx(0.45)    # only B (drifted to 0.45) is sold
    assert gross.iloc[1] == pytest.approx(0.55)


def _demo():
    data = make_demo_data(cfg.WATCHLIST[:10] + ["SPY"], n_days=900, seed=5)
    bench = data.pop("SPY")["Close"]
    return data, bench.iloc[260:], bench


def test_momentum_costs_reduce_returns_monotonically():
    data, bc, full = _demo()
    finals = []
    for c in (0, 10, 50):
        with settings(COST_BPS=c):
            eq, _ = momentum_rotation(data, bc, full)
        finals.append(eq.iloc[-1])
        assert (eq.attrs["gross_exposure"] <= 1 + 1e-9).all()
    assert finals[0] > finals[1] > finals[2]


def test_momentum_sells_names_that_leave_the_universe():
    data, bc, full = _demo()
    member = pd.DataFrame(True, index=bc.index, columns=list(data))
    eq_all, _ = momentum_rotation(data, bc, full, member)
    held = eq_all.attrs["gross_exposure"]
    member[:] = False
    eq_none, _ = momentum_rotation(data, bc, full, member)
    assert (eq_none.attrs["gross_exposure"] == 0).all()
    assert held.max() > 0


def test_vol_target_respects_leverage_cap():
    idx = pd.bdate_range("2020-01-01", periods=400)
    r = pd.Series(np.random.default_rng(1).normal(0, 0.001, 400), index=idx)  # ~1.6% vol
    eq = 100 * (1 + r).cumprod()
    eq.attrs["gross_exposure"] = pd.Series(0.5, index=idx)
    with settings(VOL_TARGET=0.15, MAX_LEVERAGE=1.5, COST_BPS=0, BORROW_RATE=0.0):
        scaled = apply_vol_target(eq)
    ratio = (scaled.pct_change() / eq.pct_change()).iloc[70:]
    assert ratio.max() <= 3.0 + 1e-9                 # L <= 1.5 / 0.5 gross
