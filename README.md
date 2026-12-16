# Market Signal System

![tests](https://github.com/oliverjameswarren-blip/market-signal-system/actions/workflows/tests.yml/badge.svg)

A daily-bar backtester for two long-only US equity rules: a 55-day breakout with
ATR stops (simulated bar by bar, fills at the next open) and a monthly 12-1
momentum ranking (target weights that drift between rebalances), with a
point-in-time universe, a look-ahead null test with a positive control, and
significance tests that account for how many variants were tried.

The main finding is negative. In the v0.1 real-data runs, with the stock list
chosen with hindsight (today's largest companies), momentum's 2014-21 Sharpe was
1.07. On a list fixed
in January 2014 it was 0.45, and on point-in-time Dow membership 0.54, against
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
about 0.35. The SE of a *difference* between two Sharpes shrinks with the
correlation rho of the two return series (Jobson-Korkie/Memmel). The log records
each run's beta and volatility, so rho = beta x vol_SPY / vol: 0.63 for momentum
on the 2014 list and 0.62 on the Dow. That gives an SE of about 0.31 for
(momentum - SPY), so the shortfalls are z = -1.5 and -1.2: underperformance is
likely but not significant at 5% (the z-scores assume i.i.d. normal returns).
The alpha regression is more direct: all 12 non-hindsight runs have negative
alpha. Leaving out the vol-target rows, which v0.1 computed wrongly, the
information ratios run from -0.36 to -0.02. SPY's Sharpe and vol (0.898, 0.170)
are taken from the v0.1 result files.

**Selection.** `results/experiments.csv` logs 19 distinct trials (18
configurations; the hindsight ensemble was run twice, under different code). The
best hindsight result (1.07) has a deflated Sharpe of 0.90 against zero with the
19 trials treated as independent, and 0.92 with N reduced for the correlation
the trials share through SPY (rho_i x rho_j: a one-factor approximation, and a
lower bound if residual correlations are non-negative, which is likely for
variants of the same book). Deflating the information ratio instead, the best hindsight
result scores 0.54-0.76 and the best non-hindsight result (IR -0.02) under 0.1.
Full tables: [`results/significance.txt`](results/significance.txt).

Breakout's base rule returned 1.5% a year on the 2014 list and 1.0% on the Dow
(beta 0.18 and 0.25), with drawdowns of 15% and 20% against SPY's 34%: low
market exposure, not alpha.

### Look-ahead null test with a positive control

`random_walk_test.py` runs both rules unchanged on 100 simulated 20-stock
markets with zero expected return. A rule using only past data has zero expected
gross P&L there. As a positive control, the same runs are repeated with signals
allowed to see 1 or 5 days of future prices (`Config.PEEK_DAYS`).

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

At zero cost neither rule differs from zero; with costs both lose about their
trading costs. Breakout's planted leaks are caught by a wide margin. Momentum's are
weak by construction: it trades at the close after its decision, so a 1-day peek
only reveals the price it then trades at, and 12-1 momentum skips the latest
month, so a 5-day peek reaches only the 200-day trend filter, not the ranking.
The test therefore has little power against short leaks in the momentum book;
the truncation tests below are the main check there. The minimum detectable mean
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
| Sizing | 1% of equity at risk, max 15% per name, max 8 names; whole shares | equal weight in the top 5; unfilled slots in cash |
| Between trades | shares held | weights drift with prices |
| Costs | 10 bp per side on every fill | 10 bp on traded weight, \|target - drifted\| |
| Missing bar | no trading; marked at last close | a trade due that day is done on the name's next bar; the move is booked on the next bar; indicators use the name's own bars (a forced exit still sells at the last price) |
| Price history ends | sold at the last close (optimistic, see below) | sold at the next close, at the last price |
| Universe exit | sold at the next open | sold at the next close |
| Risk-free rate | 0 (overstates Sharpe when rates are high) | 0 |

The two books use different execution times. Breakout signals come from the daily
bar and can fill at the next open; the momentum ranking is a month-end portfolio
decision and is modelled with a full day of implementation lag.

Selling at the last close when a price history ends uses the knowledge that no
further bar is coming. For a cash takeover that is close to reality; for a
bankruptcy or a delisting after a gap it overstates the exit price.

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
`tests/test_signals.py`), and by the null test above. Neither can catch the
end-of-history exit described above, which is a modelling assumption.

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
- No factor model beyond the market, no regime split, and a flat cost model with
  no market impact.
- The demo data (`--demo`) is a one-factor simulation for exercising the code.
  Each stock has a fixed drift, which is exactly what momentum exploits, so demo
  momentum shows positive alpha by construction.

## Running it

```bash
pip install -r requirements.txt   # exact versions: requirements-lock.txt
pytest -q                         # 68 tests, offline, ~20 s
python random_walk_test.py        # null test and positive control, ~10 min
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
| `stats.py` | Sharpe SE (Lo/Mertens), PSR, deflated Sharpe, stationary bootstrap, Jobson-Korkie/Memmel, Newey-West alpha, Holm |
| `data.py` | Yahoo download; OHLC simulator |
| `random_walk_test.py`, `significance.py` | null test; significance of logged results |
| `reporting.py`, `main.py` | tables, charts, experiment log; CLI |
| `live/` | headline sentiment (VADER), SEC Form 4 purchases, Telegram alerts; scan only |

Telegram alerts read `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID` from the environment.
Not investment advice.
