# Market Signal System

![tests](https://github.com/oliverjameswarren-blip/market-signal-system/actions/workflows/tests.yml/badge.svg)

A daily-bar backtester for two long-only US equity rules, a 55-day breakout with
ATR stops and a monthly 12-1 momentum ranking, used to ask one question: does
the momentum result I first got survive once the stock list stops using
hindsight?

It doesn't. With today's 20 largest companies as the universe, momentum's
2014-21 Sharpe was 1.07. On a list fixed in January 2014 it is 0.42, and on
point-in-time Dow membership 0.55, against 0.90 for SPY. Nothing tested beats
SPY, and nothing is significant. Across the S&P 500 names with price data, the
standard momentum spread lost money over the same years (below).

![equity curves](docs/equity.png)

## Results (development period 2014-21; the 2022+ holdout has not been opened)

Real Yahoo Finance data, engine v0.8, annualised Sharpe, risk-free rate 0.
Full tables: `results/real_compare_static.txt`, `results/real_compare_djia.txt`.

| Variant | 2014 list | Point-in-time Dow |
|---|---|---|
| 1. Breakout (55-day) | 0.26 | 0.14 |
| 2. Ensemble 20/55/100 | 0.25 | 0.26 |
| 3. Breakout + market filter | 0.24 | 0.09 |
| 4. Momentum (12-1, top 5) | 0.42 | 0.55 |
| 5. Breakout, vol target 15% | 0.24 | 0.11 |
| 6. 50% breakout + 50% SPY | 0.81 | 0.72 |
| SPY | 0.90 | 0.90 |


- **Against SPY:** the standard error of one 8-year Sharpe is about 0.35.
  Momentum's shortfall is z = -1.6 (2014 list) and -1.1 (Dow); Newey-West alpha
  t-statistics run from -1.05 to -0.04. No variant's difference from SPY
  survives a Holm correction.
- **Power:** at these SEs only a Sharpe gap of about 1.0 would be detected with
  80% probability, so "no evidence of alpha" is a weak statement. The
  S&P 500 test below has more names but the same eight years, so its power is
  similar.
- **Selection:** every run is logged (`results/experiments.csv`) and counted as a
  trial. The best candidate (half SPY) has a deflated Sharpe below 0.95
  ([`results/significance.txt`](results/significance.txt)).
- **Breakout** made 1.7% a year on the 2014 list with beta 0.19 and a 17%
  drawdown: low market exposure, not skill.
- **Data noise:** downloads of the same Yahoo prices differ in the 6th
  significant figure, which moved the breakout Sharpe between 0.20 and 0.29.
  Runs now read a saved snapshot, and `robustness.py` reports the spread, so
  breakout figures are good to one decimal place.

## S&P 500 momentum deciles

The 20-30 stock books can't detect much, so `sp500_momentum.py` runs the
standard test. Each month it ranks every stock that was in the S&P 500 at the
time by its 12-1 return, then holds equal-weighted deciles for a month. It
regresses winners-minus-losers (WML) on the Fama-French factors and UMD. The
method was pushed to GitHub (ef81c31) before it was run on real data. Three
ticker symbols were corrected after the first run; both runs are in the
[changelog](CHANGELOG.md).

| Holding months 2014-01 to 2021-12 (n = 96) | Mean %/month | Ann. Sharpe |
|---|---|---|
| WML, before costs | -0.30 | -0.16 |
| WML, after 10 bp per side | -0.42 | -0.22 |
| Winners decile, after costs | 0.96 | 0.78 |
| SPY | 1.22 | 1.07 |

- **Construction:** WML has a correlation of 0.90 with UMD (loading 1.31,
  t = 15), so it measures the same thing as the academic factor. Momentum as a
  whole had a weak 2014-21.
- **Alpha:** on FF3 + UMD it is -3.6% a year (t = -1.4). The winners decile
  alone, after costs, has an alpha of -3.7% a year (t = -2.2).
- **Power:** over eight years only a true Sharpe of about 1.0 would be reliably
  detected.
- **Missing data:** Yahoo has no usable history for 196 of the 744 names;
  coverage is 72% of members in 2012 and 91% in 2021. The gaps include delisted
  companies and holes in Yahoo's own data. That is survivorship bias of unknown
  size. It is also why the -30% delisting sensitivity changes nothing. Closing
  the gap needs CRSP data.

Full output: [`results/sp500_momentum.txt`](results/sp500_momentum.txt).

## Checking for look-ahead

`random_walk_test.py` runs both rules on 100 simulated markets with zero
expected return, then again with a planted leak (signals that see 1, 5 or 25
days ahead). With no leak neither rule makes money before costs (breakout
t = 1.3, momentum t = 0.4); the 5-day leak gives breakout t = 106 and the 25-day
leak gives momentum t = 48. The simulator itself had two bugs on the way, the
first being the sigma^2/2 upward drift of exp(cumsum(normals)), which showed
up as a +0.21 momentum Sharpe on "random" data.

Detail, engine assumptions, the reproducibility fix and known gaps (including
an unsourced 2014 list) are in [`docs/methodology.md`](docs/methodology.md).

## Running it

```bash
pip install -r requirements.txt   # exact versions: requirements-lock.txt
pytest -q                         # 96 tests, offline, ~15 s
python random_walk_test.py        # null test and positive control, ~8 min
python significance.py            # SEs and deflated Sharpe from the experiment log
python main.py compare --demo     # full pipeline on simulated data
python main.py compare                  # real data: downloads once to data/, then reads the snapshot
python main.py compare --universe djia   # point-in-time Dow
python robustness.py                     # Sharpe spread under 1e-6 price noise
python figures.py                        # docs/equity.png from the saved daily returns
python sp500_momentum.py                 # momentum deciles on point-in-time S&P 500 membership
python main.py scan --equity 25000       # today's signals (news / Form 4 filters need network)
```

| File | Contents |
|---|---|
| `config.py` | frozen `Config` dataclass; variants are `DEFAULT.replace(...)` |
| `backtest.py` | bar-by-bar breakout engine, `BookResult`, performance and trade statistics |
| `strategies.py` | momentum ranking, drifting-weight portfolio, ensemble, vol target, SPY core blend |
| `signals.py`, `risk.py` | indicators and entry rule; stops and sizing |
| `universe.py` | point-in-time Dow membership, 2013-26 |
| `sp500_momentum.py`, `universe_data/` | 12-1 momentum deciles on point-in-time S&P 500 membership; factor regressions on Fama-French + UMD |
| `stats.py` | Sharpe SE (Mertens, and HAC), PSR, minimum track record, deflated Sharpe, stationary bootstrap, Jobson-Korkie/Memmel, Newey-West alpha, Holm |
| `data.py` | Yahoo download; OHLC simulator |
| `random_walk_test.py`, `significance.py` | null test; significance of logged results |
| `reporting.py`, `main.py`, `figures.py` | tables, charts, experiment log; CLI; README figure |
| `live/` | headline sentiment (VADER), SEC Form 4 purchases, Telegram alerts; scan only |

## Authorship

The strategies, the original backtester and the research behind it (the
survivorship test and the sigma^2/2 simulator bug) are my own work from
October-November 2026. Putting it on GitHub, every version, including the first
commit, was prepared with an AI assistant (Claude), so every commit carries a
co-author line.

Telegram alerts read `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID` from the environment.
Not investment advice.
