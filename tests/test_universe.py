import pandas as pd

import universe


def test_dow_has_exactly_30_members_every_day():
    days = pd.bdate_range("2014-01-02", "2026-11-01")
    counts = universe.membership_mask(days, universe.ALL_TICKERS).sum(axis=1)
    assert (counts == 30).all()


def test_membership_changes_on_effective_dates():
    days = pd.bdate_range("2015-03-17", "2015-03-20")
    m = universe.membership_mask(days, ["AAPL", "T"])
    assert not m.at[pd.Timestamp("2015-03-18"), "AAPL"] and m.at[pd.Timestamp("2015-03-19"), "AAPL"]
    assert m.at[pd.Timestamp("2015-03-18"), "T"] and not m.at[pd.Timestamp("2015-03-19"), "T"]


def test_nothing_before_trading_start():
    days = pd.bdate_range("2013-10-01", "2013-12-31")
    assert not universe.membership_mask(days, universe.ALL_TICKERS).to_numpy().any()


def test_current_members_for_the_live_scan():
    now = universe.current_members("2025-01-02")
    assert len(now) == 30
    assert {"NVDA", "SHW", "AMZN"} <= set(now) and not {"GE", "XOM", "INTC", "WBA"} & set(now)
