# Methodology and detail

The README gives the results; this file has the detail behind them.

## Against SPY

One Sharpe from 8 years of daily data has a standard error of
about 0.35 (0.30-0.35 with a HAC correction for autocorrelation). The SE of a
*difference* of two Sharpes shrinks with their correlation (Jobson-Korkie/Memmel):
momentum's correlation with SPY is 0.62-0.64, so SE(momentum - SPY) is 0.30-0.31 and its
shortfalls are z = -1.6 (2014 list) and -1.1 (Dow). Newey-West alpha t-statistics
run from -1.05 to -0.04. Several breakout variants have raw p-values below
0.05 for a Sharpe *lower* than SPY's, but none survives a Holm correction across the six
variants (smallest adjusted p: 0.16 analytic, 0.10 bootstrap, both on the Dow). The fair summary is "no evidence of alpha", with a caveat on
power: at an SE of 0.30-0.38 (all variants except the SPY blend) only a Sharpe gap of about 0.85-1.05 would be
detected with 80% probability, so the test could not have found a realistic edge
either.

## Selection

`results/experiments.csv` logs every run; `significance.py` counts
each distinct configuration under each code version as a trial (hindsight and
v0.1-code runs count in N but are not candidates). The best candidate, the 50%
SPY blend on the 2014 list, has a deflated Sharpe below 0.95 under every
treatment of trial correlation, so it is not significant even against cash, and
half of it is SPY. No candidate has a positive information ratio.
Tables: [`results/significance.txt`](../results/significance.txt).

## Reproducibility

Yahoo's adjusted prices change in about the 6th significant figure between
downloads, and that was enough to move the breakout Sharpe on the 2014 list
between 0.20 and 0.29 across five downloads of the same settings: a marginal
entry flips, and one trade changes the path after it. From v0.8, backtests read a
saved snapshot (`data/prices_<universe>_<start>.csv.gz`, created on the first run;
`--refresh` downloads again), and `robustness.py` reruns all variants with each
bar scaled by (1 + e), e ~ N(0, 1e-6). Breakout Sharpes move by a few hundredths
under that noise (`results/robustness*.txt`); momentum does not move at all.
Quote breakout results to one decimal place. Entries under 2% of equity are
skipped, so leftover cash can't take one of the 8 slots with a sliver of a
position; that alone cut the spread by 10-75%. The snapshots are not in the
repo, because Yahoo's terms may not allow republishing its data; the experiment log
records a hash of the prices each run used.

## Look-ahead null test with a positive control

`random_walk_test.py` runs both rules unchanged on 100 simulated 20-stock
markets with zero expected return. A rule using only past data has zero expected
gross P&L there. As a positive control, the same runs are repeated with signals
allowed to see 1, 5 or 25 days of future prices. The leak is planted from outside
the strategy code (`random_walk_test.peek` swaps in leaky signal functions), so
nothing in the live code paths exists only for the test.

| Rule | Case | Mean Sharpe | t (100 seeds) |
|---|---|---|---|
| Breakout | null, 0 bp | 0.04 | 1.3 |
| Breakout | null, 10 bp | -0.07 | -2.3 |
| Momentum | null, 0 bp | 0.01 | 0.4 |
| Momentum | null, 10 bp | -0.03 | -1.2 |
| Breakout | 1-day peek, 10 bp | 0.98 | 38 |
| Breakout | 5-day peek, 10 bp | 2.59 | 106 |
| Momentum | 1-day peek, 10 bp | -0.03 | -1.0 |
| Momentum | 5-day peek, 10 bp | 0.26 | 9.2 |
| Breakout | 25-day peek, 10 bp | 2.03 | 77 |
| Momentum | 25-day peek, 10 bp | 1.57 | 48 |

At zero cost neither rule differs from zero. The paired 0 bp vs 10 bp runs (same
seeds) differ by 0.10 for breakout and 0.04 for momentum, so the losses with
costs are the costs. Breakout's planted leaks are caught by a wide margin. Momentum's short leaks are
weak by construction: it trades at the close after its decision, so a 1-day peek
only reveals the price it then trades at, and 12-1 momentum skips the latest
month, so a 5-day peek reaches only the 200-day trend filter. A 25-day peek
reaches the ranking itself and is caught at t = 48. The minimum detectable mean
Sharpe at 100 seeds (5% two-sided, 80% power) is about 0.08.

Two earlier versions of the simulator were wrong:

1. Prices built as exp(cumsum of zero-mean normals) drift up by about sigma^2/2 a
   day, since E[e^X] = e^(sigma^2/2) for X ~ N(0, sigma^2). That made momentum
   show a mean Sharpe of +0.21 on "random" data. The log-return mean must be
   log(1 + mu) - sigma^2/2.
2. Opens were drawn around the same day's close, and highs and lows independently
   of the path, so the next open already contained the day's move and stops filled
   at prices that never traded. Breakout showed -0.34 at zero cost, which a rule
   with no information cannot do on a martingale. `data.simulate_ohlc` now builds
   each bar from an overnight gap plus a 32-step intraday path and takes the high
   and low from that path.

## Engine assumptions

| | Breakout (`backtest.py`) | Momentum (`strategies.py`) |
|---|---|---|
| Signal | close of day t | close of the last trading day of the month |
| Execution | open of t+1 | close of t+1 |
| Stops | 2.5 ATR initial, 3 ATR trailing; a gap through the stop fills at the open | none |
| Sizing | 1% of equity at risk, max 15% per name, max 8 names, cut to the cash left; whole shares | equal weight in the top 5; unfilled slots in cash |
| Between trades | shares held | weights drift with prices |
| Costs | 10 bp per side on every fill | 10 bp on traded weight, \|target - drifted\| |
| Missing bar | no trading; marked at last close | a trade due that day is done on the name's next bar; the move is booked on the next bar; indicators use the name's own bars (a forced exit still sells at the last price) |
| No bar for 5 days | written off at last close x (1 - 30%); can be bought again if it trades again | same |
| Universe exit | sold at the next open | sold at the next close it has a bar |
| Risk-free rate | 0 (overstates Sharpe when rates are high) | 0 |

The two books use different execution times. Breakout signals come from the daily
bar and can fill at the next open; the momentum ranking is a month-end portfolio
decision and is modelled with a full day of implementation lag.

Neither engine looks at where a price series ends. A name that stops trading is
treated as a halt for 5 trading days, then written off at its last close less
30% (Shumway 1997's average for performance delistings). For a cash takeover the
true figure is near zero or positive, so this errs against the strategy. Before
v0.6 the engines sold at the last close because they knew the series ended there.

Vol targeting (`apply_vol_target`) multiplies the book's positions by L =
target / (book's realised vol over its invested days in the last 60), capped at 1.5, so total gross stays
under 1.5 even when the breakout book buys at the open. L for day t uses returns
to close t-2 and is set at close t-1, one bar after its information like the
books themselves. It only moves when the target is more than 10% away. For a
breakout book that averages well under half invested, a 15% target is not
reachable under the cap; the overlay mostly just levers the book 1.5x.

Prices are Yahoo Finance split- and dividend-adjusted. Look-ahead is checked two
ways: every variant is recomputed on truncated data and must reproduce the same
history (`tests/test_strategies.py`, `tests/test_backtest.py`,
`tests/test_signals.py`), and by the null test above.

## Known gaps

- The 2014-list breakout figures sit near the top of their noise range (e.g.
  0.26 against a median of 0.25) and most of the Dow ones near the bottom (0.14 against
  0.15); the cause is not yet understood.
- The hindsight list behind the 1.07 Sharpe (today's 20 largest, including META)
  was not saved before the watchlist was changed, so those log rows cannot be
  regenerated. Its two logged runs give different ensemble Sharpes (0.776 vs
  0.788) because the code changed between them without a log entry.
- Free data is survivor-filtered. Walgreens (Dow member 2018-24) has no free
  history after its 2025 take-private and is excluded; it fell over 2018-21, so
  this flatters the Dow results slightly. Yahoo's RTX and DD series run through
  the 2020 Carrier/Otis and 2019 Dow/Corteva spin-offs; their adjustment has not
  been checked against a second source.
- The 2014 list (`config.WATCHLIST`) was typed in from memory of end-2013
  market caps, not taken from a dated source; it appears to omit Amazon and
  Bank of America and include Intel, which was smaller. The Dow universe
  (`universe.py`) is the sourced, point-in-time one and should be preferred.
- 20-30 large caps with five held is concentrated stock-picking, not the
  academic momentum factor. The S&P 500 decile study (README) is the wider
  test; it lacks delisted names.
- The 20-30 name books are tested only against the market (the S&P 500 study
  uses FF3 + UMD), no regime split, and a flat cost model with no market impact.
- The significance report works from logged summary statistics (normal i.i.d.
  returns, a one-factor bound on trial correlation). The v0.8 runs saved daily
  returns (`results/dev_returns*.csv`); the next step is to read them back for a
  measured trial correlation matrix and PBO (CSCV).
- The demo data (`--demo`) is a one-factor simulation for exercising the code.
  Each stock has a fixed drift, which is exactly what momentum exploits, so demo
  momentum shows positive alpha by construction.
