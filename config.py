"""
All the settings for the system live here, so you can experiment
without touching the logic. Change a number, re-run the backtest, compare.
"""

# The stocks the system watches. NOTE: picking today's big winners creates
# "survivorship bias" in a backtest (we already know they did well).
# Mentioning that you know this is a big plus in quant interviews.
WATCHLIST = [
    "AAPL", "XOM", "GOOGL", "MSFT", "BRK-B", "GE", "JNJ", "WMT", "CVX", "WFC",
    "PG", "JPM", "IBM", "PFE", "T", "VZ", "ORCL", "KO", "MRK", "INTC",
]

# Which stocks the strategy may trade:
#   "static" = the WATCHLIST above, a fixed list (it contains hindsight)
#   "djia"   = the Dow Jones Industrial Average's actual members on each day,
#              a point-in-time universe (see universe.py). Or run with --universe djia.
UNIVERSE = "static"

BENCHMARK = "SPY"          # ETF that tracks the S&P 500
START_DATE = "2012-01-01"     # data starts here; 2012-13 is indicator warm-up

# --- Money and risk ---
INITIAL_CAPITAL = 100_000
RISK_PER_TRADE = 0.01      # lose at most 1% of the account if a stop is hit
MAX_POSITION_PCT = 0.15    # never put more than 15% of the account in one stock
MAX_POSITIONS = 8          # diversification: at most 8 stocks at once
COST_BPS = 10              # trading cost + slippage per trade, in basis points (0.10%)

# --- Entry rules (trend-following breakout) ---
FAST_MA = 50
SLOW_MA = 200
BREAKOUT_DAYS = 55         # buy when price closes above its 55-day high
RSI_MAX = 80               # skip if the stock is already wildly overbought

# --- Exit rules ---
STOP_ATR = 2.5             # initial stop = entry - 2.5 x ATR
TRAIL_ATR = 3.0            # trailing stop = highest close since entry - 3 x ATR
TARGET_R = 2.0             # reference profit target shown in alerts (2x the risk)

# --- Honest testing ---
# Develop and tweak ONLY on the development period. The holdout is your final
# exam: it's hidden unless you run with --holdout. Look at it once, at the end.
DEV_START = "2014-01-01"
DEV_END = "2021-12-31"
HOLDOUT_START = "2022-01-01"

# =====================================================================
#  IMPROVEMENT SWITCHES - turn ideas on/off and compare (python3 main.py compare)
# =====================================================================

# Which core strategy:  "breakout" (the original)  or  "momentum"  (monthly ranking)
STRATEGY = "breakout"

# Idea 5 - ensemble: split money across several breakout windows instead of one.
# [55] = original. Try [20, 55, 100].
BREAKOUT_WINDOWS = [55]

# Idea 3 - market filter: only open NEW trades while the S&P 500 is above its
# 200-day average (and re-enter as soon as it recovers above it).
MARKET_FILTER = False

# Idea 4 - momentum ranking settings (used when STRATEGY = "momentum")
MOMENTUM_TOP_N = 5          # hold the 5 strongest stocks, equal weight, rebalanced monthly

# Idea 1 - volatility targeting: None = off. 0.15 = aim for 15% annual volatility.
VOL_TARGET = None
MAX_LEVERAGE = 1.5          # never invest more than 150% of the account
BORROW_RATE = 0.05          # yearly interest paid on any borrowed money (above 100%)

# Idea 2 - core blend: fraction permanently held in the S&P 500 (0 = off, 0.5 = half)
CORE_WEIGHT = 0.0
