"""Every tunable parameter. Strategy variants override these via strategies.settings()."""

# Static universe: the 20 largest US companies by market cap at the start of 2014,
# chosen as of that date so the list carries no hindsight. (The first version used
# today's largest companies; that list was not saved, see README "Provenance".)
WATCHLIST = [
    "AAPL", "XOM", "GOOGL", "MSFT", "BRK-B", "GE", "JNJ", "WMT", "CVX", "WFC",
    "PG", "JPM", "IBM", "PFE", "T", "VZ", "ORCL", "KO", "MRK", "INTC",
]

# "static" = WATCHLIST above; "djia" = point-in-time Dow membership (universe.py)
UNIVERSE = "static"

BENCHMARK = "SPY"
START_DATE = "2012-01-01"  # 2012-13 is indicator warm-up

# --- Capital and risk ---
INITIAL_CAPITAL = 100_000
RISK_PER_TRADE = 0.01      # equity lost if the initial stop is hit (before gaps)
MAX_POSITION_PCT = 0.15    # max weight per name at entry
MAX_POSITIONS = 8
COST_BPS = 10              # per side, commission + half-spread + slippage

# --- Breakout entry ---
FAST_MA = 50
SLOW_MA = 200
BREAKOUT_DAYS = 55         # close above the prior 55-day high
RSI_MAX = 80

# --- Exits ---
STOP_ATR = 2.5             # initial stop = entry - 2.5 x ATR
TRAIL_ATR = 3.0            # trailing stop = highest close since entry - 3 x ATR
TARGET_R = 2.0             # reference target shown in live alerts only

# --- Sample split --- (holdout is hidden unless --holdout is passed; not yet used)
DEV_START = "2014-01-01"
DEV_END = "2021-12-31"
HOLDOUT_START = "2022-01-01"

# --- Strategy variants (see `main.py compare`) ---
STRATEGY = "breakout"       # "breakout" or "momentum"
BREAKOUT_WINDOWS = [55]     # >1 window = equal-capital ensemble of sub-books
MARKET_FILTER = False       # new entries only while SPY > its 200-day MA

MOMENTUM_TOP_N = 5          # top-N by 12-1 momentum, equal weight, monthly rebalance

VOL_TARGET = None           # e.g. 0.15: scale gross exposure to 15% annualised vol
MAX_LEVERAGE = 1.5          # cap on gross exposure / equity
BORROW_RATE = 0.05          # annual rate on gross exposure above 100% of equity

CORE_WEIGHT = 0.0           # fraction held in SPY, rebalanced monthly
