"""Stops and position sizing for the breakout book."""
import config as cfg


def initial_stop(entry_price: float, atr: float) -> float:
    return entry_price - cfg.STOP_ATR * atr


def trailing_stop(current_stop: float, highest_close: float, atr: float) -> float:
    """Ratchets up with the highest close; never moves down."""
    return max(current_stop, highest_close - cfg.TRAIL_ATR * atr)


def position_size(equity: float, entry_price: float, stop_price: float) -> int:
    """Fixed-fractional sizing: a stop-out at stop_price loses RISK_PER_TRADE of
    equity (more if the price gaps through the stop), capped at MAX_POSITION_PCT
    of equity. Higher-ATR names therefore get smaller positions."""
    risk_per_share = entry_price - stop_price
    if risk_per_share <= 0:
        return 0
    shares_by_risk = (equity * cfg.RISK_PER_TRADE) / risk_per_share
    shares_by_cap = (equity * cfg.MAX_POSITION_PCT) / entry_price
    return int(min(shares_by_risk, shares_by_cap))


def profit_target(entry_price: float, stop_price: float) -> float:
    return entry_price + cfg.TARGET_R * (entry_price - stop_price)
