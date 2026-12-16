from hypothesis import given
from hypothesis import strategies as st

import config as cfg
import risk


def test_position_risks_one_percent():
    # 1% of 100k = 1,000 at risk; 5 a share -> 200 shares (15% cap = 150 shares would bind at 100)
    equity, entry, stop = 100_000, 50.0, 45.0
    shares = risk.position_size(equity, entry, stop)
    assert shares == int(equity * cfg.RISK_PER_TRADE / (entry - stop))
    assert shares * (entry - stop) <= equity * cfg.RISK_PER_TRADE


def test_position_capped_at_max_weight():
    equity, entry = 100_000, 100.0
    shares = risk.position_size(equity, entry, entry - 0.01)   # tiny stop -> huge risk-based size
    assert shares * entry <= equity * cfg.MAX_POSITION_PCT


def test_invalid_stop_gives_no_position():
    assert risk.position_size(100_000, 100.0, 101.0) == 0


def test_trailing_stop_never_moves_down():
    stop = risk.trailing_stop(90.0, highest_close=95.0, atr=5.0)   # 95 - 3*5 = 80 < 90
    assert stop == 90.0
    assert risk.trailing_stop(90.0, highest_close=120.0, atr=5.0) == 120.0 - cfg.TRAIL_ATR * 5.0


@given(equity=st.floats(1e3, 1e8), entry=st.floats(1, 5000), stop_frac=st.floats(0.001, 0.5))
def test_sizing_invariants(equity, entry, stop_frac):
    stop = entry * (1 - stop_frac)
    shares = risk.position_size(equity, entry, stop)
    assert shares >= 0
    assert shares * (entry - stop) <= equity * cfg.RISK_PER_TRADE + 1e-6
    assert shares * entry <= equity * cfg.MAX_POSITION_PCT + 1e-6
