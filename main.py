"""
Command-line entry point.

    python main.py backtest     # current config vs SPY on the development period
    python main.py compare      # all variants side by side, with Sharpe SEs and tests vs SPY
    python main.py scan         # today's signals, with entry, stop and size
Options: --universe djia, --demo (simulated data, never logged), --holdout (reveals 2022+).
"""
import argparse
import hashlib
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg
import risk
from alerts import send_alert
from backtest import performance, trade_stats
from data import download_prices, make_demo_data
from signals import add_indicators, score_latest
from stats import annual_sharpe_se, bootstrap_sharpe_diff, holm
from strategies import build_strategy, describe_settings, settings

EXPERIMENT_LOG = Path("results/experiments.csv")


def universe_tickers():
    if cfg.UNIVERSE == "djia":
        import universe
        for t, why in universe.NO_FREE_DATA.items():
            print(f"  i {t} left out: {why}")
        return [t for t in universe.ALL_TICKERS if t not in universe.NO_FREE_DATA]
    return list(cfg.WATCHLIST)


def load(demo, start=None):
    tickers = universe_tickers() + [cfg.BENCHMARK]
    print("Loading data...")
    data = make_demo_data(tickers) if demo else download_prices(tickers, start or cfg.START_DATE)
    bench = data.pop(cfg.BENCHMARK)
    return data, bench


def print_table(title, rows):
    print(f"\n{title}")
    print(pd.DataFrame(rows).to_string(float_format=lambda x: f"{x:,.3f}"))


def prepare(demo, start):
    data, bench = load(demo, start)
    full_bench_close = bench["Close"]
    bench_close = full_bench_close.loc[full_bench_close.index[cfg.SLOW_MA + 60]:]  # skip warm-up
    member = None
    if cfg.UNIVERSE == "djia":
        import universe
        member = universe.membership_mask(bench_close.index, data.keys())
    return data, bench_close, full_bench_close, member


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "n/a"


def _data_hash(data: dict, bench_close: pd.Series) -> str:
    h = hashlib.sha1()
    for t in sorted(data):
        h.update(t.encode())
        h.update(np.ascontiguousarray(data[t]["Close"].to_numpy()).tobytes())
    h.update(np.ascontiguousarray(bench_close.to_numpy()).tobytes())
    return h.hexdigest()[:10]


def log_experiment(name: str, dev_metrics: dict, saw_holdout: bool, data_hash: str) -> int:
    """Append one row per evaluated variant. The trial count feeds the deflated
    Sharpe in significance.py, so every real-data run is logged, never edited."""
    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "name": name,
           "settings": describe_settings(), "tickers": " ".join(universe_tickers()),
           "git": _git_sha(), "data_hash": data_hash, "saw_holdout": saw_holdout,
           **{f"dev {k}": round(float(v), 4) for k, v in dev_metrics.items()}}
    EXPERIMENT_LOG.parent.mkdir(exist_ok=True)
    old = pd.read_csv(EXPERIMENT_LOG) if EXPERIMENT_LOG.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(EXPERIMENT_LOG, index=False)
    return len(old) + 1


def cmd_backtest(demo, start=None, show_holdout=False):
    data, bench_close, full_bench_close, member = prepare(demo, start)
    equity, log = build_strategy(data, bench_close, full_bench_close, member)
    spy_equity = cfg.INITIAL_CAPITAL * bench_close / bench_close.iloc[0]
    print(f"\nSettings: {describe_settings()}")

    periods = {"Development": (cfg.DEV_START, cfg.DEV_END)}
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

    if isinstance(log, pd.DataFrame) and "pnl" in log:
        if not show_holdout:      # trade stats must not include holdout trades
            log = log[log.entry_date <= pd.Timestamp(cfg.DEV_END)]
        label = "development + holdout" if show_holdout else "development period"
        print(f"\n=== Trade statistics ({label}) ===")
        for k, v in trade_stats(log).items():
            print(f"  {k:20s} {v:,.3f}" if isinstance(v, float) else f"  {k:20s} {v}")
        log.to_csv("trades.csv", index=False)

    if "Development" in results and not demo:
        n = log_experiment("backtest", results["Development"], show_holdout, _data_hash(data, bench_close))
        print(f"\nLogged as experiment #{n} in {EXPERIMENT_LOG}.")

    end = None if show_holdout else cfg.DEV_END
    plot({"Strategy": equity.loc[cfg.DEV_START:end], "S&P 500 (SPY)": spy_equity.loc[cfg.DEV_START:end]},
         f"backtest{suffix()}.png", holdout_line=show_holdout)


def cmd_compare(demo, start=None, show_holdout=False):
    """Run every improvement idea side by side on the development period."""
    data, bench_close, full_bench_close, member = prepare(demo, start)
    variants = {
        "1. Original breakout": {},
        "2. Ensemble 20/55/100": {"BREAKOUT_WINDOWS": [20, 55, 100]},
        "3. Market filter": {"MARKET_FILTER": True},
        "4. Momentum ranking": {"STRATEGY": "momentum"},
        "5. Vol target 15%": {"VOL_TARGET": 0.15},
        "6. 50% S&P core": {"CORE_WEIGHT": 0.5},
    }
    a, b = (cfg.DEV_START, None) if show_holdout else (cfg.DEV_START, cfg.DEV_END)
    dh = _data_hash(data, bench_close)
    curves, dev_rows, hold_rows, tests = {}, {}, {}, {}
    spy_dev_ret = bench_close.loc[cfg.DEV_START:cfg.DEV_END].pct_change().dropna()
    for name, overrides in variants.items():
        print(f"  running {name}...")
        with settings(**overrides):
            equity, _ = build_strategy(data, bench_close, full_bench_close, member)
            eq_dev = equity.loc[cfg.DEV_START:cfg.DEV_END]
            dev = performance(eq_dev, bench_close.loc[cfg.DEV_START:cfg.DEV_END])
            if not demo:
                log_experiment(name, dev, show_holdout, dh)
        tests[name] = bootstrap_sharpe_diff(eq_dev.pct_change().dropna(), spy_dev_ret)
        dev_rows[name] = dev
        if show_holdout:
            hold_rows[name] = performance(equity.loc[cfg.HOLDOUT_START:], bench_close.loc[cfg.HOLDOUT_START:])
        curves[name] = equity.loc[a:b] / equity.loc[a:b].iloc[0] * cfg.INITIAL_CAPITAL

    spy = bench_close.loc[a:b]
    curves["S&P 500 (SPY)"] = cfg.INITIAL_CAPITAL * spy / spy.iloc[0]
    dev_rows["S&P 500 (SPY)"] = performance(curves["S&P 500 (SPY)"].loc[:cfg.DEV_END], spy.loc[:cfg.DEV_END])
    keep = ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Beta vs SPY"]
    table = pd.DataFrame(dev_rows).loc[keep]
    years = len(spy_dev_ret) / 252
    table.loc["Sharpe SE"] = [annual_sharpe_se(s, years) for s in table.loc["Sharpe"]]
    names = list(tests)
    adj = holm([tests[n]["p_value"] for n in names])
    table.loc["Sharpe - SPY"] = [tests[n]["diff"] for n in names] + [np.nan]
    table.loc["p (vs SPY)"] = [tests[n]["p_value"] for n in names] + [np.nan]
    table.loc["p Holm"] = adj + [np.nan]
    print_table(f"=== Development period {cfg.DEV_START} to {cfg.DEV_END} ===", table)
    print("Sharpe SE: Lo (2002) i.i.d. approximation. p: paired stationary bootstrap of the Sharpe\n"
          "difference vs SPY (2,000 resamples, mean block 20 days); Holm-adjusted across variants.")
    if show_holdout:
        sp_h = bench_close.loc[cfg.HOLDOUT_START:]
        hold_rows["S&P 500 (SPY)"] = performance(sp_h, sp_h)
        print_table(f"=== HOLDOUT {cfg.HOLDOUT_START} onwards ===", pd.DataFrame(hold_rows).loc[keep])
    else:
        print("\nHoldout hidden; --holdout reveals it.")
    plot(curves, f"compare{suffix()}.png", holdout_line=show_holdout)


def suffix():
    return "" if cfg.UNIVERSE == "static" else f"_{cfg.UNIVERSE}"


def plot(curves, filename, holdout_line=False):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed - skipping chart)")
        return
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    for name, eq in curves.items():
        style = {"color": "black", "lw": 2} if "SPY" in name else {}
        ax1.plot(eq, label=name, **style)
        ax2.plot(eq / eq.cummax() - 1, **style)
    if holdout_line:
        ax1.axvline(pd.Timestamp(cfg.HOLDOUT_START), color="grey", ls="--", label="Holdout starts")
    ax1.set_ylabel("Portfolio value ($)"); ax1.legend(fontsize=8); ax1.set_title("Equity curve")
    ax2.set_ylabel("Drawdown")
    fig.tight_layout(); fig.savefig(filename, dpi=120); plt.close(fig)
    print(f"Saved chart to {filename}")


def cmd_scan(demo, use_alt_data):
    from alt_data import insider_buying, news_sentiment
    data, _ = load(demo)
    rows, alerts = [], []
    for t, df in data.items():
        last = add_indicators(df).iloc[-1]
        row = {"Ticker": t, "Close": last["Close"], "Score/5": score_latest(last),
               "RSI": last["rsi"], "Momentum": last["momentum"], "Vol x avg": last["volume_ratio"]}
        if use_alt_data and not demo:
            row["News"], _ = news_sentiment(t)
            row["Insider buys $"] = insider_buying(t)
        rows.append(row)

        news_ok = row.get("News") is None or row["News"] > -0.2   # veto on clearly bad news
        if last["entry_signal"] and news_ok:
            entry = last["Close"]
            stop = risk.initial_stop(entry, last["atr"])
            shares = risk.position_size(cfg.INITIAL_CAPITAL, entry, stop)
            alerts.append(
                f"BUY ALERT {t}\n"
                f"  Entry: ~${entry:,.2f} (at next open)\n"
                f"  Stop-loss: ${stop:,.2f} ({stop / entry - 1:.1%})\n"
                f"  Reference target ({cfg.TARGET_R:.0f}R): ${risk.profit_target(entry, stop):,.2f}\n"
                f"  Then trail stop {cfg.TRAIL_ATR} x ATR below highest close; exit if close < {cfg.FAST_MA}-day MA\n"
                f"  Size: {shares} shares (risks {cfg.RISK_PER_TRADE:.0%} of ${cfg.INITIAL_CAPITAL:,})"
            )

    table = pd.DataFrame(rows).sort_values("Score/5", ascending=False)
    print("\n=== Watchlist scan ===")
    print(table.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print()
    for a in alerts:
        send_alert(a + "\n")
    if not alerts:
        print("No entry signals today.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Market Signal System")
    p.add_argument("command", choices=["backtest", "compare", "scan"])
    p.add_argument("--demo", action="store_true", help="simulated offline data (not logged)")
    p.add_argument("--start", help="backtest start date, e.g. 2005-01-01")
    p.add_argument("--holdout", action="store_true", help="reveal the final test period")
    p.add_argument("--no-alt-data", action="store_true", help="skip news and insider checks")
    p.add_argument("--universe", choices=["static", "djia"],
                   help="static = config.WATCHLIST; djia = point-in-time Dow members (universe.py)")
    args = p.parse_args()
    if args.universe:
        cfg.UNIVERSE = args.universe
    if args.command == "backtest":
        cmd_backtest(args.demo, args.start, args.holdout)
    elif args.command == "compare":
        cmd_compare(args.demo, args.start, args.holdout)
    else:
        cmd_scan(args.demo, not args.no_alt_data)
