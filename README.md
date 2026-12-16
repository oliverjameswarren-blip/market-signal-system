# Market Signal System

![tests](https://github.com/oliverjameswarren-blip/market-signal-system/actions/workflows/tests.yml/badge.svg)

An event-driven backtester for two long-only US equity rules: a 55-day breakout
with ATR stops, and a monthly 12-1 momentum ranking. The project's main finding
is negative. Momentum's Sharpe of 1.07 over 2014-21 came from choosing the stock
list with hindsight. On a list fixed in 2014 it was 0.45, and on point-in-time
Dow membership 0.54, against 0.90 for SPY. None of these differences is
statistically significant over eight years, so the honest conclusion is "no
evidence of an edge", not "the strategy is disproven".

## Results (development period 2014-21; 2022+ holdout not yet opened)

Real-market results, produced by v0.1 of the engine (see *What changed in v0.2*):

| Universe | Momentum Sharpe | Breakout Sharpe | Best variant | SPY |
|---|---|---|---|---|
| Today's 20 largest (chosen with hindsight) | 1.07 | 0.72 | 1.07 (momentum) | 0.90 |
| 20 largest as of Jan 2014 | 0.45 | 0.25 | 0.81 (50% SPY core) | 0.90 |
| Point-in-time Dow members | 0.54 | 0.16 | 0.74 (50% SPY core) | 0.90 |

Every Sharpe above has a standard error of about **0.35** (Lo 2002, 8 years of
daily data), so 1.07 vs 0.90 is within one standard error, and so is 0.54 vs
0.90. `significance.py` treats the 19 distinct configurations in
`results/experiments.csv` as trials. The best of 19 would be expected to reach
a Sharpe of 0.62 by luck alone, and the deflated Sharpe of the best result (1.07)
is 0.90, below the usual 0.95 bar. Full tables: `results/significance.txt`.

Breakout's drawdowns were 15-21% against SPY's 34%, but at a beta of about 0.25
it returned 0.6-2.1% a year: low market exposure, not alpha.

### Look-ahead null test (`random_walk_test.py`, reproducible offline)

Both rules are run unchanged on 20 simulated markets with zero expected return.
A rule that sees the future would make money here.

| Rule | Costs | Mean Sharpe | t (20 seeds) |
|---|---|---|---|
| Breakout | 0 bp | 0.01 | 0.16 |
| Breakout | 10 bp | -0.10 | -1.42 |
| Momentum | 0 bp | 0.07 | 1.20 |
| Momentum | 10 bp | 0.03 | 0.49 |

At zero cost neither rule is distinguishable from zero, so there is no evidence
of leakage; with costs, breakout loses roughly its trading costs. The test has
limited power: an SE of 0.06-0.07 rules out a leak worth more than about 0.15 of
Sharpe, not every leak. Two earlier versions of this test were wrong in
instructive ways:

1. Prices built as exp(cumsum of zero-mean normals) drift *up* by about σ²/2 a
   day, since E[e^X] = e^(σ²/2). That made momentum look profitable on "random"
   data (mean Sharpe +0.21). The fix is a log-return mean of -σ²/2.
2. Opens were drawn around the same day's close, and highs and lows were drawn
   independently of the path. So the next-day open already contained the day's
   move, and stops fired at prices that never traded. Breakout showed a Sharpe of
   -0.34 even at zero cost, which is impossible for a rule using only past data
   on a martingale. `data.simulate_ohlc` now builds each bar from an overnight
   gap plus a 32-step intraday path, and takes the high and low from that path.

## Engine assumptions

| | Breakout (`backtest.py`) | Momentum (`strategies.py`) |
|---|---|---|
| Signal | close of day t | close of the last trading day of the month |
| Execution | open of t+1 | close of t+1 |
| Stops | 2.5 ATR initial, 3 ATR trailing; a gap through the stop fills at the open | none |
| Sizing | 1% of equity at risk per trade, max 15% per name, max 8 names | equal weight in top 5, unfilled slots in cash |
| Between trades | positions held | weights drift with prices |
| Costs | 10 bp per side on every fill | 10 bp on traded weight, \|target - drifted\| |
| Missing bars | no trading; marked at last close | no trading; zero return |
| Risk-free rate | 0 (overstates Sharpe when rates are high) | 0 |

Prices are Yahoo Finance split- and dividend-adjusted closes. Indicators use data
up to t only; `tests/test_signals.py` and `tests/test_backtest.py` check this by
recomputing on truncated data and requiring identical history.

## What changed in v0.2

Fixes found by independent review and by the new tests. The v0.1 real-data
numbers above have not been re-run yet: Yahoo is not reachable from the machine
used for v0.2. The expected direction of each change is noted.

- **Momentum costs.** v0.1 held constant weights every day, which is an implied
  daily rebalance whose turnover was never charged. Weights now drift, and costs
  are charged on the turnover actually traded. A dollar-holdings reference
  implementation in `tests/test_strategies.py` agrees to 1e-10. Writing it found
  a second bug: costs were charged on the previous day's NAV. *Lowers v0.1
  momentum figures slightly.*
- **Volatility targeting** levered the whole equity curve, cash included, and
  paid borrow on idle cash. It now scales position exposure, with borrow only on
  gross exposure above 100% and costs on exposure changes. *v0.1 vol-target
  numbers are not meaningful and are left out of the table.*
- **SPY core blend** was rebalanced daily at no cost. It is now rebalanced
  monthly, with drift and costs.
- **Stale prices.** Signals and opens were forward-filled across missing bars,
  so a delisted name could keep a stale buy signal. Now a name can only trade on
  days it has a bar.
- **Holdout leak.** Trade statistics printed during development included
  2022+ trades. They are now cut at the end of the development period.
- **Experiment log.** It now records the ticker list, git SHA and a data hash,
  and demo runs are no longer logged.
- Sortino now uses downside deviation over all days. `compare` reports Sharpe
  SEs, a paired stationary-bootstrap test of each variant's Sharpe minus SPY's,
  and Holm-adjusted p-values. The engine loop runs on NumPy arrays, which made
  it about 2.4x faster with identical output.

## Provenance and known gaps

- The hindsight list behind the 1.07 Sharpe (today's largest 20, including
  META) was not saved before `config.WATCHLIST` was changed to the 2014 list.
  So its log rows and `results/real_data_v1/today_largest_hindsight.txt` cannot
  be regenerated, and its two runs give slightly different ensemble Sharpes
  (0.776 vs 0.788) because the code changed between them unlogged.
- Free data is survivor-filtered too. Walgreens (Dow member 2018-24) has no free
  history after its 2025 take-private, so it is excluded. It fell over 2018-21,
  so excluding it flatters the Dow results slightly.
- 20-30 large caps with the top 5 held is concentrated stock-picking, not the
  academic momentum factor. Testing on point-in-time S&P 500 membership, with
  decile portfolios, is the next step.
- No regime split, no factor regression, and a flat cost model with no market
  impact.

## Running it

```bash
pip install -r requirements.txt
pytest -q                                   # 36 tests, offline, ~4 s
python random_walk_test.py                  # null test, ~50 s
python significance.py                      # SEs and deflated Sharpe from the log
python main.py compare --universe djia      # real data (needs Yahoo access)
python main.py compare --demo               # same pipeline on simulated data
python main.py scan                         # today's signals (news and Form 4 filters live only)
```

| File | Contents |
|---|---|
| `backtest.py` | event-driven engine for the breakout book; performance metrics |
| `strategies.py` | momentum ranking, drifting-weight portfolio, ensemble, vol target, core blend |
| `signals.py`, `risk.py` | indicators and entry rule; stops and sizing |
| `universe.py` | point-in-time Dow membership, 2013-26 |
| `stats.py` | Sharpe SE (Lo/Mertens), PSR, deflated Sharpe, stationary bootstrap, Holm |
| `data.py` | Yahoo download; OHLC simulator |
| `random_walk_test.py`, `significance.py` | null test; significance of logged results |
| `alt_data.py`, `alerts.py` | VADER headline sentiment, SEC Form 4 buys, Telegram alerts (live scan only) |

Telegram alerts read `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID` from the environment.
Not investment advice.
