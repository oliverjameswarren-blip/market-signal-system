# Market Signal System

![tests](https://github.com/6m4kffbr64-lgtm/market-signal-system/actions/workflows/tests.yml/badge.svg)

A rules-based equity signal and risk-management system with an event-driven
backtester, benchmarked against the S&P 500.

**Main finding:** momentum's 24.7% a year (Sharpe 1.07) on today's largest stocks fell to 5.8%
(Sharpe 0.45) on 2014's largest and Sharpe 0.54 on point-in-time Dow membership, below the
S&P 500 (0.90). The edge was survivorship bias, so the strategy was rejected and the 2022+
holdout is still unused. Details below.

## Setup

```bash
pip install -r requirements.txt
python main.py backtest --demo    # check everything runs (fake data)
python main.py backtest           # real backtest, 2015 to today
python main.py compare            # all improvement ideas side by side
python main.py scan               # today's alerts
```
(On a Mac, type `python3` instead of `python`.)

## Honest testing workflow

1. Experiment using only the **development period** (2014-2021). Results for
   2022 onwards are hidden by default.
2. Change switches in `config.py`, run `backtest` or `compare`. Every run is
   logged in `experiments.csv`.
3. When you've chosen ONE final version, reveal the holdout once:
   `python main.py backtest --holdout`. That is your honest result.

## Improvement switches (config.py)

| Switch | Idea |
|---|---|
| `STRATEGY = "momentum"` | Monthly ranking: hold top-N stocks by 12-1 momentum while the S&P 500 is in an uptrend |
| `BREAKOUT_WINDOWS = [20, 55, 100]` | Ensemble: split capital across several breakout windows |
| `MARKET_FILTER = True` | Only open new trades while the S&P 500 is above its 200-day average |
| `VOL_TARGET = 0.15` | Scale exposure to target 15% annual volatility (max 1.5x, borrowing cost included) |
| `CORE_WEIGHT = 0.5` | Hold half permanently in the S&P 500 |

## How it works

| File | Job |
|---|---|
| `config.py` | Every tunable setting (watchlist, risk %, stop distances) |
| `data.py` | Downloads adjusted prices from Yahoo Finance, or makes demo data |
| `signals.py` | Indicators (MAs, ATR, RSI, 12-1 momentum, volume) and the entry rule |
| `risk.py` | Stop-loss, trailing stop and position sizing |
| `backtest.py` | Replays history day by day; computes Sharpe, drawdown, beta, alpha |
| `alt_data.py` | News sentiment (VADER on headlines) and insider purchases (SEC Form 4) |
| `alerts.py` | Prints alerts, optionally sends them to Telegram |
| `strategies.py` | Momentum ranking, ensemble, volatility targeting and core blend |
| `main.py` | Command-line entry point |

**Entry:** price above its 200-day MA, 50-day MA above 200-day, close breaks
the prior 55-day high, positive 12-1 momentum, RSI below 80. In the live scan,
clearly negative news sentiment vetoes the trade.

**Exit:** initial stop 2.5 ATR below entry; trailing stop 3 ATR below the
highest close; exit if the close falls below the 50-day MA.

**Sizing:** each trade risks 1% of equity; max 15% per stock; max 8 positions.

## Avoiding the classic backtest mistakes

- **Look-ahead bias:** signals use the close of day t, fills happen at the open of day t+1.
- **Realistic stops:** gap-downs fill at the open, not at the stop price.
- **Costs:** 10 bps per trade.
- **Overfitting:** a locked holdout period (2022+) and a log of every experiment.
- **Momentum check:** on pure-noise data the momentum strategy averages ~0 Sharpe (no look-ahead).
- **Sanity check:** on random-walk demo data the strategy shows no edge, as it should.

## Tests

`pytest -q` runs offline on simulated data (and on every push via GitHub Actions):

- `test_signals.py`: indicators computed on truncated data equal the full-data values (no look-ahead);
  the breakout level excludes today's high.
- `test_backtest.py`: the equity curve up to any date is unchanged when later prices are added;
  no entries means flat equity; metrics are checked on a known series.
- `test_risk.py`: 1% risk sizing, the 15% position cap, and a trailing stop that never moves down.
- `test_random_walk.py`: the null-test simulator has zero expected price change (log mean −σ²/2),
  and the naive version would drift up by about σ²/2 a day.

## Known limitations

- **Survivorship bias:** the static watchlist is today's large caps, which flatters past results.
  `--universe djia` removes this with point-in-time Dow membership (see below).
- **Random-walk test, breakout only:** breakout's negative mean Sharpe on simulated data (about -0.34
  even at zero cost) is partly an artefact: the simulated intraday lows are drawn independently of the
  close path, so stops fire at prices the close never reaches. Momentum's -0.04 uses closes only and is
  the cleaner look-ahead check.
- News and insider data are not in the backtest because point-in-time history isn't available for free.
- Risk-free rate assumed zero in the Sharpe ratio.

## Telegram alerts (optional)

Create a bot with @BotFather, then set `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID`
as environment variables.

*Educational project, not investment advice.*

## Point-in-time universe (added 18 Nov 2026)

`python main.py compare --universe djia` trades only stocks that were in the Dow Jones
Industrial Average on each day. Membership dates are in `universe.py` (source: Wikipedia,
"Historical components of the Dow Jones Industrial Average"). New positions only in members;
a stock that leaves the index is sold at the next open. Trading starts from cash on
1 Jan 2014, and the 2022+ holdout stays hidden. Output: `results_djia_pit.txt`, `compare_djia.png`.

Development period 2014-21 (risk-free rate 0):

| Universe | Momentum CAGR | Momentum Sharpe | Best variant Sharpe |
|---|---|---|---|
| Today's 20 largest (original list, hindsight) | 24.7% | 1.07 | 1.07 (momentum) |
| 20 largest as of 2014 (static list) | 5.8% | 0.45 | 0.81 (50% S&P core) |
| Point-in-time Dow membership | 7.7% | 0.54 | 0.74 (50% S&P core) |
| S&P 500 (SPY) | 14.8% | 0.90 | |
| Dow ETF (DIA) | 12.9% | 0.77 | |

Without hindsight (the 2014 list or point-in-time Dow membership), no variant beats the index on CAGR or Sharpe.
Only the original, hindsight-picked list does (momentum 1.07, 50% S&P core 0.97 vs SPY 0.90), so the original edge was hindsight in the stock list.

Caveats:
- Walgreens (member Jun 2018 - Feb 2024) is left out: it was taken private in 2025 and Yahoo
  no longer serves its history. It fell over 2018-21, so its absence can only flatter results slightly.
  (Free data has survivorship bias of its own.)
- The Dow is 30 price-weighted blue chips, not "the 20 largest", so this is the same rules on a
  different, hindsight-free large-cap universe.
- Yahoo's adjusted prices carry DuPont -> DowDuPont ("DD") and United Technologies -> Raytheon
  Technologies ("RTX") continuously through the mergers (checked for jumps around the change dates).
- Regression check: with the static universe, the edited code gives exactly the old code's equity
  curves on identical data (520/680/490 trades for the 55/20/100-day windows, zero difference).
