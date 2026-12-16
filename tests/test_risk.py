from hypothesis import given
from hypothesis import strategies as st

import risk

RISK, CAP = 0.01, 0.15


def test_position_risks_one_percent():
    # 1% of 100k = 1,000 at risk at 5 a share -> 200 shares (the 15% cap allows 300)
    shares = risk.position_size(100_000, 50.0, 45.0, RISK, CAP)
    assert shares == 200


def test_position_capped_at_max_weight():
    equity, entry = 100_000, 100.0
    shares = risk.position_size(equity, entry, entry - 0.01, RISK, CAP)   # tiny stop -> huge risk size
    assert shares == int(equity * CAP / entry)


def test_invalid_stop_gives_no_position():
    assert risk.position_size(100_000, 100.0, 101.0, RISK, CAP) == 0


def test_trailing_stop_never_moves_down():
    assert risk.trailing_stop(90.0, highest_close=95.0, atr=5.0, atr_mult=3.0) == 90.0   # 80 < 90
    assert risk.trailing_stop(90.0, highest_close=120.0, atr=5.0, atr_mult=3.0) == 105.0


@given(equity=st.floats(1e3, 1e8), entry=st.floats(1, 5000), stop_frac=st.floats(0.001, 0.5),
       risk_frac=st.floats(0.001, 0.05), cap=st.floats(0.01, 1.0))
def test_sizing_invariants(equity, entry, stop_frac, risk_frac, cap):
    stop = entry * (1 - stop_frac)
    shares = risk.position_size(equity, entry, stop, risk_frac, cap)
    assert shares >= 0
    assert shares * (entry - stop) <= equity * risk_frac * (1 + 1e-12)
    assert shares * entry <= equity * cap * (1 + 1e-12)
    assert (shares + 1) * (entry - stop) > equity * risk_frac or (shares + 1) * entry > equity * cap
