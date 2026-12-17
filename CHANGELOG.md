# Changelog

The README's real-market numbers come from v0.8 on real data (re-run 17 Dec 2026
on a machine with Yahoo access). Earlier entries note what each fix was expected
to do to the v0.1 numbers.

A note on the git history: the project was developed from October 2026 (the
experiment log has runs from 7 Oct and 18 Nov) but only put under git on
16 Dec 2026, when v0.1-v0.5 were committed in one sitting from saved copies.
Commits from v0.6 on are made as the work happens.

## v0.9 (specification committed before running on real data)

- `sp500_momentum.py`: 12-1 momentum deciles on point-in-time S&P 500
  membership (`universe_data/sp500_membership.csv`, from fja05680/sp500),
  equal weight, monthly, 10 bp per side, holding months 2014-01 to 2021-12.
  Winners-minus-losers is regressed on Fama-French 3 factors + UMD with
  Newey-West errors. Delisting return 0, with -30% as a sensitivity.
- `stats.ols_newey_west`: multi-factor OLS with HAC errors (`newey_west_alpha`
  now uses it).

### Data fix after the first real-data run

The specification did not change. Both runs are reported; the first is in the
commit before this one.

- **First run:** 199 of 744 index tickers had no Yahoo prices; coverage 72%
  (2012) to 91% (2021). WML gross -0.29%/mo (Sharpe -0.16), net -0.41%/mo
  (-0.22), FF3 + UMD alpha -3.48%/yr (t -1.3), correlation with UMD 0.90.
- **Bug:** three tickers were missing only because of outdated symbols. Yahoo
  keeps Fiserv under FISV again, not FI; NLOK is now GEN; MMC is now MRSH.
- **Second run:** 196 missing, coverage 72% to 91%. WML gross -0.30%/mo
  (Sharpe -0.16), net -0.42%/mo (-0.22), FF3 + UMD alpha -3.64%/yr (t -1.4),
  correlation with UMD 0.90.
- Symbols missing from a batch download are now retried individually. This
  recovered none of them: the remaining gaps are in Yahoo's data, including
  names such as BK, EA and AVB whose pre-2022 daily history it no longer serves.
- The -30% delisting sensitivity is uninformative here: Yahoo lacks the
  delisted members altogether, so no series ends while its company is in the
  index.

## v0.8.1

- README cut to one page with an equity-curve figure (`figures.py`, built from
  `results/dev_returns*.csv`); detail moved to `docs/methodology.md`.
- Known gaps now says the 2014 list was typed from memory, not a dated source,
  and appears to miss Amazon and Bank of America. No numbers changed.

## v0.8

- **Real-data rerun.** Both universes re-run on the current engine. Momentum
  0.42 (2014 list) and 0.55 (Dow) against SPY's 0.90, vs 0.45 and 0.54 in v0.1;
  the conclusion is unchanged.
- **Results depended on the download.** Yahoo's adjusted prices differ in about
  the 6th significant figure between downloads, which moved the 2014-list
  breakout Sharpe between 0.20 and 0.29 for identical settings. Backtests now read
  a saved price snapshot (`data/`, not published; `--refresh` re-downloads), and
  `robustness.py` reports the spread under 1e-6 noise (one factor per bar, so the
  bar stays consistent and highs are not pushed up).
- Entries under 2% of equity are skipped (`MIN_POSITION_PCT`): slivers bought
  with leftover cash were taking slots and made the results fragile.
- `significance.py`: a trial is a configuration under a given commit (reruns on
  the same commit collapse; a code change makes a new trial). Candidates are the
  latest commit's runs. Names come from `compare`, not `backtest`.

## v0.7

- **v0.6's delisting rule locked a name out after any gap longer than 5 days.**
  The "gone" flag never reset, so a long halt was a permanent ban in the momentum
  book (the breakout book could re-enter). Write-offs are now one-day events and a
  name that trades again is an ordinary name.
- Momentum universe exits on a day with no bar wait for the next bar, as other
  trades do.
- Breakout entries are cut to the cash left instead of being skipped (8 x 15%
  can exceed 100%).
- Vol target charges the daily trading needed to hold L constant, L(L-1)|r|.
- **Deflated Sharpe corrected twice for trial correlation** (N_eff together with
  the cross-trial variance, which correlation already shrinks). Now either all N
  with the cross-trial variance, or N_eff with the 1/n sampling variance. The
  "deflated vs SPY" column treated SPY's Sharpe as known and is gone; the
  deflated IR is the SPY comparison.
- Holm-adjusted p-values across trials in the significance report and for the
  Jobson-Korkie test in `compare`; `compare` also reports the HAC Sharpe SE and
  the minimum track record length.
- 25-day peek added to the null test: the first leak that reaches the 12-1
  ranking.
- The NYSE holiday calendar used only to count 2,015 days is replaced by the
  number.

## v0.6

None of these changes moves the null-test results (re-run: every mean Sharpe
within 0.001 of v0.5).

- **Crash on an idle ensemble window.** An empty sub-book's trades frame had
  object dtypes, and concatenating it made `trade_stats` fail on `.dt`. Trades
  frames now have fixed dtypes and empty sub-books are skipped.
- **Delisting no longer uses future information.** Both engines used to sell a
  name at its last close because they knew its series ended there; momentum also
  marked the name untradable on that basis. Now a name is treated as halted
  until it has had no bar for `DELIST_GRACE` (5) days, then written off at its
  last close x (1 + `DELIST_RETURN`), -30% by default. A 4-day halt is not a
  delisting (tested).
- **Fault injection moved out of the strategy code.** `Config.PEEK_DAYS` is
  gone; `random_walk_test.peek` plants the leak by wrapping the signal
  functions. The 12-1 momentum formula is now one function used by both books.
- **Statistics.** HAC (Newey-West) Sharpe SE, minimum track record length, PSR
  with n - 1. The significance report no longer quotes the hindsight trial's
  deflated Sharpe, takes the trial variance from candidate trials only, deflates
  against SPY's Sharpe as well as 0, reports alpha t-statistics instead of a
  count of negative signs, and gives a second lower bound on trial correlation
  from the spread of the Sharpes.
- The core blend reports gross from the drifted weights, not the target.
- The trailing stop starts from the entry-day close (the docs said "highest
  close"; the code started from the open).
- Tests: hand-computed trade P&L and R, universe exit at the next open, market
  filter, ensemble = sum of sub-books, blend against the dollar-holdings
  reference, delisting and halts, size of the paired Sharpe and HAC alpha tests
  under the null, HAC SE coverage on AR(1) returns.

## v0.5.1

- Pandas 2.x compatibility fix and the warm-up regression test (listed under
  v0.5 below; committed separately).

## v0.5

- **Momentum warm-up and gap handling.** The 12-1 momentum and 200-day trend were
  computed on prices already cut to the backtest window, so the book could not
  trade for its first ~250 days (most of 2014 in the real-data runs since v0.2),
  and one missing bar blanked a name's 200-day average for 200 days. Both are now
  computed on each name's full own history and then aligned to trading days.
- **Momentum bought names with no further data** when a name's last bar fell on a
  decision date (bought at a stale price, sold the next day). No name is traded on
  a day it has no bar.
- **Vol target** now scales by the book's own realised vol instead of vol per unit
  of exposure divided by yesterday's gross. The old form levered an empty
  breakout book to the cap and threw away the book's own sizing (Sharpe 0.91 ->
  0.62 on demo data; now 0.86). Leverage is lagged one more bar so the overlay
  acts on information one bar old, like the books.
- A momentum trade due on a day the name has no bar is done on its next bar,
  not skipped until the next month.
- Boolean reindexing no longer relies on `fillna` downcasting, which failed under
  pandas 2.x with warnings as errors (the Python 3.10 CI leg); pandas floor 2.2.
- `describe()` adds a hash of a non-default watchlist; the demo `compare` header
  shows the actual window. Regression test for the warm-up fix.

## v0.4

- **Vol target could blow through its leverage cap.** The cap was MAX_LEVERAGE /
  yesterday's gross, so a book 6% invested could be levered 25x, and the breakout
  book then bought at the open on top of it (2.6x end-of-day gross on demo data;
  one name could reach 150% of equity). Leverage now multiplies positions and is
  capped at MAX_LEVERAGE itself, so gross never exceeds the cap. The per-unit
  return used for the vol estimate divides by average exposure over the day, not
  the previous close's. Leverage only moves outside a 10% no-trade band and is
  held through cash days instead of resetting to 1.
- **Momentum rebalanced at stale prices** on days a name had no bar; that name
  now keeps its drifted weight. The final, partial month is no longer a decision date.
- `significance.py` derives each trial's correlation with SPY from its logged
  beta and volatility, and reports the Jobson-Korkie/Memmel z-score vs SPY and the
  information ratio for every trial; the effective trial count uses the
  one-factor lower bound on trial correlation; the deflated *information ratio*
  is reported alongside the deflated Sharpe.
- `Config.describe()` includes every non-default field, so two configurations
  cannot be logged as the same trial.
- Demo data is a one-factor market (SPY ~17% vol, stock betas 0.7-1.3) instead of
  independent random walks.
- Tests go through `momentum_rotation` for missing bars and gap-day rebalances,
  check the gross cap on the breakout book with a changing gross, check the
  no-trade band, and run a fast positive control (8 seeds) in CI.

## v0.3

Engine
- **Missing bars in the momentum book.** Returns were `pct_change().fillna(0)`, so
  a move across a missing bar (100, NaN, 110) was dropped entirely. Returns are
  now taken against the last available close, booking the whole move on the
  next bar.
- **Positions whose price history ends.** Breakout positions were frozen at
  their last mark forever, tying up capital and a slot. Both books now sell at
  the last close (breakout: same day; momentum: next close at the last price).
- **Vol target.** Charged costs on every change in exposure, including changes
  caused by the book's own trades, which are already costed: those trades were
  paid for twice. Costs are now on the overlay's own leverage changes only.
  Leverage is now target / (position vol x gross), so a half-invested book runs
  at the target rather than at half of it; flat days are excluded from the vol
  estimate instead of entering as zero returns. A test checks realised vol is
  within 5% of target on simulated data.
- **Holdout filter on trade statistics** used entry date only, so a trade opened
  in 2021 and closed in 2022 brought in a holdout exit price. Trades must now
  open and close inside the window.
- **Core blend** treated the final, partial month as a month-end rebalance.

Statistics
- `compare` adds an OLS alpha on SPY with Newey-West standard errors, the
  Jobson-Korkie/Memmel test of equal Sharpe (with the SE of the *difference*,
  which shrinks with correlation), and Mertens SEs using sample skew and kurtosis.
- Bootstrap p-values use (1 + count) / (1 + B), so they are never exactly 0; the
  resampling is vectorised.
- `significance.py`: the deflated Sharpe is reported for the best non-hindsight
  trial as well as the best overall, across a range of effective trial counts
  (the trials are correlated variants, so N = 19 overstates the search). The
  sample length comes from an NYSE holiday calendar (2,015 days) instead of an
  estimate. The P(SR > SPY) column was removed: it treated SPY's Sharpe as known
  and ignored the correlation; the paired tests in `compare` replace it.
- Null test: 100 seeds instead of 20, a minimum detectable effect for each row,
  and a positive control (`Config.PEEK_DAYS`) that plants a 1- and 5-day
  look-ahead to show the test can detect one.

Code
- `config.py` is a frozen `Config` dataclass passed explicitly to every stage;
  variants are `cfg.replace(...)`. The module-level `settings()` monkey-patch is
  gone, so tests cannot leak state into each other.
- Every stage returns a `BookResult` (equity, gross exposure, trades, turnover)
  instead of passing gross exposure through `Series.attrs`; trades are a
  `Trade` dataclass.
- `main.py` is CLI only; tables, charts and the experiment log are in
  `reporting.py`. The data hash covers OHLC, not just closes. `compare` saves
  daily returns of every variant (`results/dev_returns*.csv`) so the paired
  tests can be rerun offline.
- `scan --universe djia` scans current members only (it scanned every name that
  had ever been in the index) and sizes on `--equity`.
- Live-only code (news sentiment, Form 4, Telegram) moved to `live/`.
- CI: installs from `requirements.txt`, Python 3.10-3.13, warnings as errors, a
  demo pipeline smoke run, and a check that `significance.py` reproduces the
  committed report. `requirements-lock.txt` records exact versions.

## v0.2

- **Momentum costs.** v0.1 held constant weights every day, an implied daily
  rebalance whose turnover was never charged. Weights now drift between monthly
  rebalances and costs are charged on traded turnover. A dollar-holdings
  reference implementation agrees to 1e-10; writing it found that costs were
  charged on the previous day's NAV. *Lowers v0.1 momentum figures slightly.*
- **Vol targeting** levered the whole equity curve, cash included, and paid
  borrow on idle cash. *v0.1 vol-target numbers are not meaningful.*
- **SPY core blend** was rebalanced daily at no cost; now monthly with costs.
- **Stale prices.** Signals and opens were forward-filled across missing bars,
  so a delisted name could keep a stale buy signal.
- **Holdout leak.** Development-period trade statistics included 2022+ trades.
- **Simulator.** Two errors in the null test's price generator, described in
  the README.
- Experiment log records tickers, git SHA and data hash; demo runs are not logged.
- Sortino uses downside deviation over all days.
- Added `stats.py` (Sharpe SE, PSR, deflated Sharpe, stationary bootstrap, Holm)
  and `significance.py`.

## v0.1

Breakout and momentum books, point-in-time Dow universe, zero-drift null test,
experiment log. Real-data results in `results/real_data_v1/`.
