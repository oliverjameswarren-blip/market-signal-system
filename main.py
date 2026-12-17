"""
Command-line entry point.

    python main.py backtest     # one configuration vs SPY on the development period
    python main.py compare      # all variants, with Sharpe SEs, HAC alpha and paired tests vs SPY
    python main.py scan         # today's signals, with entry, stop and size
Options: --universe djia, --demo (simulated data, never logged), --holdout (reveals 2022+).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import risk
from backtest import performance, trade_stats, trades_in_window
from config import DEFAULT, Config
from data import download_prices, load_snapshot, make_demo_data, save_snapshot
from reporting import EXPERIMENT_LOG, RESULTS, data_hash, log_experiment, plot, print_table, save_returns
from signals import add_indicators, score_latest
from stats import (
    TRADING_DAYS,
    annual_sharpe_se,
    bootstrap_sharpe_diff,
    holm,
    min_track_record,
    moments,
    newey_west_alpha,
    sharpe_diff_test,
    sharpe_se_hac,
)
from strategies import build_strategy

VARIANTS: dict[str, dict[str, object]] = {
    "1. Original breakout": {},
    "2. Ensemble 20/55/100": {"BREAKOUT_WINDOWS": (20, 55, 100)},
    "3. Market filter": {"MARKET_FILTER": True},
    "4. Momentum ranking": {"STRATEGY": "momentum"},
    "5. Vol target 15%": {"VOL_TARGET": 0.15},
    "6. 50% S&P core": {"CORE_WEIGHT": 0.5},
}


def universe_tickers(cfg: Config, current_only: bool = False, verbose: bool = False) -> list[str]:
    if cfg.UNIVERSE != "djia":
        return list(cfg.WATCHLIST)
    import universe
    if verbose:
        for t, why in universe.NO_FREE_DATA.items():
            print(f"  i {t} left out: {why}")
    names = universe.current_members() if current_only else universe.ALL_TICKERS
    return [t for t in names if t not in universe.NO_FREE_DATA]


SNAPSHOTS = Path(__file__).resolve().parent / "data"


def snapshot_path(cfg: Config, start: str | None) -> Path:
    return SNAPSHOTS / f"prices_{cfg.UNIVERSE}_{start or cfg.START_DATE}.csv.gz"


def load(cfg: Config, demo: bool, start: str | None = None, current_only: bool = False,
         refresh: bool = False) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Backtests read the saved price snapshot (data/), downloading it once; the
    live scan (current_only) always downloads."""
    tickers = universe_tickers(cfg, current_only, verbose=True) + [cfg.BENCHMARK]
    print("Loading data...")
    path = snapshot_path(cfg, start)
    if demo:
        data = make_demo_data(tickers)
    elif not current_only and path.exists() and not refresh:
        data = load_snapshot(path)
        print(f"  prices from {path.relative_to(SNAPSHOTS.parent)} (--refresh to download again)")
    else:
        data = download_prices(tickers, start or cfg.START_DATE)
        if not current_only:
            save_snapshot(data, path)
    bench = data.pop(cfg.BENCHMARK)
    return data, bench


def prepare(cfg: Config, demo: bool, start: str | None, refresh: bool = False
            ) -> tuple[dict[str, pd.DataFrame], pd.Series, pd.Series, pd.DataFrame | None]:
    data, bench = load(cfg, demo, start, refresh=refresh)
    full_bench_close = bench["Close"]
    bench_close = full_bench_close.loc[full_bench_close.index[cfg.SLOW_MA + 60]:]  # skip warm-up
    member = None
    if cfg.UNIVERSE == "djia":
        import universe
        member = universe.membership_mask(bench_close.index, data.keys())
    return data, bench_close, full_bench_close, member


def suffix(cfg: Config) -> str:
    return "" if cfg.UNIVERSE == "static" else f"_{cfg.UNIVERSE}"


def cmd_backtest(cfg: Config, demo: bool, start: str | None = None, show_holdout: bool = False,
                 refresh: bool = False) -> None:
    data, bench_close, full_bench_close, member = prepare(cfg, demo, start, refresh)
    book = build_strategy(data, bench_close, full_bench_close, cfg, member)
    equity = book.equity
    spy_equity = cfg.INITIAL_CAPITAL * bench_close / bench_close.iloc[0]
    print(f"\nSettings: {cfg.describe()}")

    periods: dict[str, tuple[str, str | None]] = {"Development": (cfg.DEV_START, cfg.DEV_END)}
    if show_holdout:
        periods["HOLDOUT (final test)"] = (cfg.HOLDOUT_START, None)
        periods["Development + holdout"] = (cfg.DEV_START, None)
    results = {}
    for name, (a, b) in periods.items():
        eq, sp, bc = equity.loc[a:b], spy_equity.loc[a:b], bench_close.loc[a:b]
        if len(eq) < 30:
            print(f"\n(not enough data for {name})")
            continue
        results[name] = performance(eq, bc)
        print_table(f"=== {name}: {eq.index[0].date()} to {eq.index[-1].date()} ===",
                    {"Strategy": results[name], "S&P 500 (SPY)": performance(sp, bc)})
    if not show_holdout:
        print(f"\nHoldout ({cfg.HOLDOUT_START} onwards) hidden; --holdout reveals it.")

    if book.trades is not None and not book.trades.empty:
        trades = trades_in_window(book.trades, cfg.DEV_START, None if show_holdout else cfg.DEV_END)
        label = "development + holdout" if show_holdout else "development period"
        print(f"\n=== Trade statistics ({label}; opened and closed inside it) ===")
        for k, v in trade_stats(trades).items():
            print(f"  {k:20s} {v:,.3f}" if isinstance(v, float) else f"  {k:20s} {v}")
        RESULTS.mkdir(exist_ok=True)
        trades.to_csv(RESULTS / f"trades{suffix(cfg)}.csv", index=False)

    if "Development" in results and not demo:
        n = log_experiment("backtest", cfg, list(data), results["Development"], show_holdout,
                           data_hash(data, bench_close))
        print(f"\nLogged as experiment #{n} in {EXPERIMENT_LOG}.")

    end = None if show_holdout else cfg.DEV_END
    plot({"Strategy": equity.loc[cfg.DEV_START:end], "S&P 500 (SPY)": spy_equity.loc[cfg.DEV_START:end]},
         f"backtest{suffix(cfg)}.png", cfg.HOLDOUT_START if show_holdout else None)


def compare_table(dev_curves: dict[str, pd.Series], spy_close: pd.Series) -> pd.DataFrame:
    """Development-period statistics of each variant against SPY on the same days."""
    spy_ret = spy_close.pct_change().dropna()
    rows = {}
    for name, eq in dev_curves.items():
        r = eq.pct_change().dropna()
        m = performance(eq, spy_close)
        skew, kurt = moments(r)
        alpha = newey_west_alpha(r, spy_ret)
        jk = sharpe_diff_test(r, spy_ret)
        boot = bootstrap_sharpe_diff(r, spy_ret)
        rows[name] = {
            "CAGR": m["CAGR"], "Volatility": m["Volatility"], "Sharpe": m["Sharpe"],
            "Sharpe SE": annual_sharpe_se(m["Sharpe"], len(r) / 252, skew, kurt),
            "Sharpe SE (HAC)": sharpe_se_hac(r) * np.sqrt(TRADING_DAYS),
            "Years for PSR(0)=95%": min_track_record(m["Sharpe"] / np.sqrt(TRADING_DAYS), 0.0, skew, kurt)
            / TRADING_DAYS,
            "Max drawdown": m["Max drawdown"], "Beta vs SPY": alpha["beta"],
            "Alpha (ann.)": alpha["alpha_ann"], "Alpha t (NW)": alpha["alpha_t"],
            "Sharpe - SPY": jk["diff"], "SE of diff": jk["se"], "corr w/ SPY": jk["rho"],
            "p JK-Memmel": jk["p_value"], "p bootstrap": boot["p_value"],
        }
    table = pd.DataFrame(rows)
    table.loc["p JK-Memmel Holm"] = holm(table.loc["p JK-Memmel"].tolist())
    table.loc["p bootstrap Holm"] = holm(table.loc["p bootstrap"].tolist())
    spy = performance(spy_close / spy_close.iloc[0], spy_close)
    table["S&P 500 (SPY)"] = np.nan
    for k in ("CAGR", "Volatility", "Sharpe", "Max drawdown"):
        table.loc[k, "S&P 500 (SPY)"] = spy[k]
    sk, ku = moments(spy_ret)
    table.loc["Sharpe SE", "S&P 500 (SPY)"] = annual_sharpe_se(spy["Sharpe"], len(spy_ret) / 252, sk, ku)
    table.loc["Beta vs SPY", "S&P 500 (SPY)"] = 1.0
    return table


def cmd_compare(cfg: Config, demo: bool, start: str | None = None, show_holdout: bool = False,
                refresh: bool = False) -> None:
    """Every variant side by side on the development period."""
    data, bench_close, full_bench_close, member = prepare(cfg, demo, start, refresh)
    dh = data_hash(data, bench_close)
    a, b = cfg.DEV_START, None if show_holdout else cfg.DEV_END
    curves, dev_curves, hold_rows = {}, {}, {}
    for name, overrides in VARIANTS.items():
        print(f"  running {name}...")
        vcfg = cfg.replace(**overrides)
        equity = build_strategy(data, bench_close, full_bench_close, vcfg, member).equity
        dev_curves[name] = equity.loc[cfg.DEV_START:cfg.DEV_END]
        if not demo:
            log_experiment(name, vcfg, list(data), performance(dev_curves[name], bench_close), show_holdout, dh)
        if show_holdout:
            hold_rows[name] = performance(equity.loc[cfg.HOLDOUT_START:], bench_close.loc[cfg.HOLDOUT_START:])
        curves[name] = equity.loc[a:b] / equity.loc[a:b].iloc[0] * cfg.INITIAL_CAPITAL

    spy_dev = bench_close.loc[cfg.DEV_START:cfg.DEV_END]
    print_table(f"=== Development period {spy_dev.index[0].date()} to {spy_dev.index[-1].date()} ===",
                compare_table(dev_curves, spy_dev))
    print("Sharpe SE: Mertens (2002) with sample skew and kurtosis. Alpha t: OLS on SPY, Newey-West SEs.\n"
          "p JK-Memmel: analytic test of equal Sharpe vs SPY. p bootstrap: paired stationary bootstrap\n"
          "(2,000 resamples, mean block 20 days). Both also Holm-adjusted across the six variants.\n"
          "Sharpe SE (HAC): no i.i.d. assumption. Years for PSR(0)=95%: minimum track record length.")
    if not demo:
        save_returns({**dev_curves, "SPY": spy_dev}, RESULTS / f"dev_returns{suffix(cfg)}.csv")

    spy = bench_close.loc[a:b]
    curves["S&P 500 (SPY)"] = cfg.INITIAL_CAPITAL * spy / spy.iloc[0]
    if show_holdout:
        sp_h = bench_close.loc[cfg.HOLDOUT_START:]
        hold_rows["S&P 500 (SPY)"] = performance(sp_h, sp_h)
        keep = ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Beta vs SPY"]
        print_table(f"=== HOLDOUT {cfg.HOLDOUT_START} onwards ===", pd.DataFrame(hold_rows).loc[keep])
    else:
        print("\nHoldout hidden; --holdout reveals it.")
    plot(curves, f"compare{suffix(cfg)}.png", cfg.HOLDOUT_START if show_holdout else None)


def cmd_scan(cfg: Config, demo: bool, use_alt_data: bool, equity: float) -> None:
    from live.alerts import send_alert
    from live.alt_data import insider_buying, news_sentiment
    data, _ = load(cfg, demo, current_only=True)
    rows, alerts = [], []
    for t, df in data.items():
        x = add_indicators(df, cfg)
        last = x.iloc[-1]
        row = {"Ticker": t, "Close": last["Close"], "Score/5": score_latest(last),
               "RSI": last["rsi"], "Momentum": last["momentum"], "Vol x avg": last["volume_ratio"]}
        if use_alt_data and not demo:
            row["News"], _ = news_sentiment(t)
            row["Insider buys $"] = insider_buying(t)
        rows.append(row)

        news_ok = row.get("News") is None or row["News"] > -0.2   # veto on clearly bad news
        if last["entry_signal"]:
            if not news_ok:
                print(f"  {t}: signal vetoed by news sentiment {row['News']:.2f}")
                continue
            ref = last["Close"]               # sized off the close; the fill is tomorrow's open
            stop = risk.initial_stop(ref, last["atr"], cfg.STOP_ATR)
            shares = risk.position_size(equity, ref, stop, cfg.RISK_PER_TRADE, cfg.MAX_POSITION_PCT)
            alerts.append(
                f"BUY ALERT {t}\n"
                f"  Reference: ${ref:,.2f} (last close; order at next open, re-size if it gaps)\n"
                f"  Stop-loss: ${stop:,.2f} ({stop / ref - 1:.1%}, {cfg.STOP_ATR} ATR)\n"
                f"  Reference target ({cfg.TARGET_R:.0f}R): ${risk.profit_target(ref, stop, cfg.TARGET_R):,.2f}\n"
                f"  Trail {cfg.TRAIL_ATR} ATR below highest close; exit on close < {cfg.FAST_MA}-day MA\n"
                f"  Size: {shares} shares ({cfg.RISK_PER_TRADE:.0%} of ${equity:,.0f} at risk)"
            )

    table = pd.DataFrame(rows).sort_values("Score/5", ascending=False)
    print("\n=== Watchlist scan ===")
    print(table.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print()
    for msg in alerts:
        send_alert(msg + "\n")
    if not alerts:
        print("No entry signals today.")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Market Signal System")
    p.add_argument("command", choices=["backtest", "compare", "scan"])
    p.add_argument("--demo", action="store_true", help="simulated offline data (not logged)")
    p.add_argument("--start", help="data start date, e.g. 2005-01-01")
    p.add_argument("--holdout", action="store_true", help="reveal the final test period")
    p.add_argument("--refresh", action="store_true", help="download prices again instead of using data/")
    p.add_argument("--no-alt-data", action="store_true", help="scan: skip news and insider checks")
    p.add_argument("--equity", type=float, default=DEFAULT.INITIAL_CAPITAL, help="scan: account equity")
    p.add_argument("--universe", choices=["static", "djia"],
                   help="static = Config.WATCHLIST; djia = point-in-time Dow members (universe.py)")
    args = p.parse_args(argv)
    cfg = DEFAULT.replace(UNIVERSE=args.universe) if args.universe else DEFAULT
    if args.command == "backtest":
        cmd_backtest(cfg, args.demo, args.start, args.holdout, args.refresh)
    elif args.command == "compare":
        cmd_compare(cfg, args.demo, args.start, args.holdout, args.refresh)
    else:
        cmd_scan(cfg, args.demo, not args.no_alt_data, args.equity)


if __name__ == "__main__":
    main()
