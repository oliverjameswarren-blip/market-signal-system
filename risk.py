"""Stops and position sizing for the breakout book. Pure functions of their inputs."""
from __future__ import annotations


def initial_stop(entry_price: float, atr: float, atr_mult: float) -> float:
    return entry_price - atr_mult * atr


def trailing_stop(current_stop: float, highest_close: float, atr: float, atr_mult: float) -> float:
    """Ratchets up with the highest close; never moves down."""
    return max(current_stop, highest_close - atr_mult * atr)


def position_size(equity: float, entry_price: float, stop_price: float,
                  risk_frac: float, max_weight: float) -> int:
    """Fixed-fractional sizing: a fill at stop_price loses risk_frac of equity
    (more on a gap through the stop), capped at max_weight of equity. Size is
    inversely proportional to ATR until the cap binds."""
    risk_per_share = entry_price - stop_price
    if risk_per_share <= 0:
        return 0
    shares_by_risk = equity * risk_frac / risk_per_share
    shares_by_cap = equity * max_weight / entry_price
    return int(min(shares_by_risk, shares_by_cap))


def profit_target(entry_price: float, stop_price: float, r_multiple: float) -> float:
    return entry_price + r_multiple * (entry_price - stop_price)
