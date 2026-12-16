"""
Risk management: where to put the stop, and how many shares to buy.
This is the part that keeps losses small - arguably more important than the entry.
"""
import config as cfg


def initial_stop(entry_price, atr):
    return entry_price - cfg.STOP_ATR * atr


def trailing_stop(current_stop, highest_close, atr):
    """The stop only ever moves UP, locking in profit as the price rises."""
    return max(current_stop, highest_close - cfg.TRAIL_ATR * atr)


def position_size(equity, entry_price, stop_price):
    """Fixed-fractional sizing: if the stop is hit we lose RISK_PER_TRADE of equity.
    Volatile stocks (big ATR) automatically get smaller positions."""
    risk_per_share = entry_price - stop_price
    if risk_per_share <= 0:
        return 0
    shares_by_risk = (equity * cfg.RISK_PER_TRADE) / risk_per_share
    shares_by_cap = (equity * cfg.MAX_POSITION_PCT) / entry_price
    return int(min(shares_by_risk, shares_by_cap))


def profit_target(entry_price, stop_price):
    return entry_price + cfg.TARGET_R * (entry_price - stop_price)
