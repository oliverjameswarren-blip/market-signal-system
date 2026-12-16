# Market Signal System

![tests](https://github.com/oliverjameswarren-blip/market-signal-system/actions/workflows/tests.yml/badge.svg)

A daily-bar backtester for two long-only US equity rules: a 55-day breakout with
ATR stops (simulated bar by bar, fills at the next open) and a monthly 12-1
momentum ranking (target weights that drift between rebalances), with a
point-in-time universe, a look-ahead null test with a positive control, and
significance tests that account for how many variants were tried.

The main finding is negative. In the v0.1 real-data runs, with the stock list
chosen with hindsight (today's largest companies), momentum's 2014-21 Sharpe was
1.07. On a list fixed in January 2014 it was 0.45, and on point-in-time Dow membership 0.54, against
0.90 for SPY. All six variants on both of those universes had negative alpha
against SPY.

## Results (development period 2014-21; the 2022+ holdout has not been opened)

Real-market results from v0.1 of the engine. They have not been re-run since the
v0.2/v0.3 fixes (see [CHANGELOG](CHANGELOG.md)) because Yahoo was not reachable
from the machine used for those versions.

| Universe | Momentum | Breakout | Best variant | SPY |
|---|---|---|---|---|
| Today's 20 largest (chosen with hindsight) | 1.07 | 0.72 | 1.07 (momentum) | 0.90 |
| 20 largest as of Jan 2014 | 0.45 | 0.25 | 0.81 (50% SPY core*) | 0.90 |
| Point-in-time Dow members | 0.54 | 0.16 | 0.74 (50% SPY core*) | 0.90 |

Annualised Sharpe ratios, risk-free rate 0 (3-month T-bills averaged under 1% a
year over 2014-21). *Half SPY; v0.1 rebalanced it daily at no cost.

**Against SPY.** One Sharpe from 8 years of daily data has a standard error of
about 0.35. The SE of a *difference* of two Sharpes shrinks with their
correlation (Jobson-Korkie/Memmel); from the logged beta and vol, rho = 0.63 for
momentum on the 2014 list and 0.62 on the Dow, so SE(momentum - SPY) is about
0.31 and the shortfalls are z = -1.5 and -1.2. Of the 10 usable non-hindsight
runs (the v0.1 vol-target runs were computed wrongly and are left out of the
evidence, though they count as trials), two have z below -1.96 on their own;
after a Holm correction the smallest adjusted p is above 0.3, and no alpha
t-statistic is below -1.0. The fair summary is "no evidence of alpha", with a
caveat on power: with an SE of 0.31, only a Sharpe difference of about 0.87 (1.0 for
the less SPY-like breakout runs) would
be detected with 80% probability, so the test could not have found a realistic
edge either.
These z-scores assume i.i.d. returns because v0.1 saved no return series;
`main.py compare` now saves them and reports a HAC (Newey-West) Sharpe SE next to
the i.i.d. one.

**Selection.** `results/experiments.csv` logs 19 distinct trials. The hindsight
runs count towards N but are not a candidate. The best candidate (50% SPY core on
the 2014 list, Sharpe 0.81) has a deflated Sharpe of 0.71-0.85 against zero,
depending on how trial correlation is treated: below 0.95, so not significant
even against cash, and half of that book is SPY anyway. No candidate has a
positive information ratio against SPY.
Full tables: [`results/significance.txt`](results/significance.txt).

Breakout's base rule returned 1.5% a year on the 2014 list and 1.0% on the Dow
(beta 0.18 and 0.25), with drawdowns of 15% and 20% against SPY's 34%: low
market exposure, not alpha.

### Look-ahead null test with a positive control

`random_walk_test.py` runs both rules unchanged on 100 simulated 20-stock
markets with zero expected return. A rule using only past data has zero expected
gross P&L there. As a positive control, the same runs are repeated with signals
allowed to see 1, 5 or 25 days of future prices. The leak is planted from outside
the strategy code (`random_walk_test.peek` swaps in leaky signal functions), so
nothing in the live code paths exists only for the test.

| Rule | Case | Mean Sharpe | t (100 seeds) |
|---|---|---|---|
| Breakout | null, 0 bp | 0.04 | 1.2 |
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

- The hindsight list behind the 1.07 Sharpe (today's 20 largest, including META)
  was not saved before the watchlist was changed, so those log rows cannot be
  regenerated. Its two logged runs give different ensemble Sharpes (0.776 vs
  0.788) because the code changed between them without a log entry.
- Free data is survivor-filtered. Walgreens (Dow member 2018-24) has no free
  history after its 2025 take-private and is excluded; it fell over 2018-21, so
  this flatters the Dow results slightly. Yahoo's RTX and DD series run through
  the 2020 Carrier/Otis and 2019 Dow/Corteva spin-offs; their adjustment has not
  been checked against a second source.
- 20-30 large caps with five held is concentrated stock-picking, not the
  academic momentum factor. Point-in-time S&P 500 membership with decile
  portfolios is the next test.
- No factor model beyond the market (momentum should be tested against UMD), no
  regime split, and a flat cost model with no market impact.
- Return series were not saved in v0.1, so the significance report assumes
  normal i.i.d. returns and uses one-factor bounds on the trial correlation.
  `compare` now saves them (`results/dev_returns*.csv`); the next step is to
  read them back for a measured trial correlation matrix and PBO (CSCV).
- The demo data (`--demo`) is a one-factor simulation for exercising the code.
  Each stock has a fixed drift, which is exactly what momentum exploits, so demo
  momentum shows positive alpha by construction.

## Running it

```bash
pip install -r requirements.txt   # exact versions: requirements-lock.txt
pytest -q                         # 84 tests, offline, ~15 s
python random_walk_test.py        # null test and positive control, ~8 min
python significance.py            # SEs and deflated Sharpe from the experiment log
python main.py compare --demo     # full pipeline on simulated data
python main.py compare --universe djia   # real data (needs Yahoo access; logged)
python main.py scan --equity 25000       # today's signals (news / Form 4 filters need network)
```

| File | Contents |
|---|---|
| `config.py` | frozen `Config` dataclass; variants are `DEFAULT.replace(...)` |
| `backtest.py` | bar-by-bar breakout engine, `BookResult`, performance and trade statistics |
| `strategies.py` | momentum ranking, drifting-weight portfolio, ensemble, vol target, SPY core blend |
| `signals.py`, `risk.py` | indicators and entry rule; stops and sizing |
| `universe.py` | point-in-time Dow membership, 2013-26 |
| `stats.py` | Sharpe SE (Mertens, and HAC), PSR, minimum track record, deflated Sharpe, stationary bootstrap, Jobson-Korkie/Memmel, Newey-West alpha, Holm |
| `data.py` | Yahoo download; OHLC simulator |
| `random_walk_test.py`, `significance.py` | null test; significance of logged results |
| `reporting.py`, `main.py` | tables, charts, experiment log; CLI |
| `live/` | headline sentiment (VADER), SEC Form 4 purchases, Telegram alerts; scan only |

## Authorship

The strategies, the original backtester and the research behind it (the
survivorship test and the sigma^2/2 simulator bug) are my own work from
October-November 2026. Putting it on GitHub, every version, including the first
commit, was prepared with an AI assistant (Claude), so every commit carries a
co-author line.

Telegram alerts read `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID` from the environment.
Not investment advice.
