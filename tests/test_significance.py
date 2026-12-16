import pandas as pd

import significance


def test_nyse_trading_day_count():
    per_year = [significance.trading_days(f"{y}-01-01", f"{y}-12-31") for y in range(2014, 2022)]
    assert per_year == [252, 252, 252, 251, 251, 252, 253, 252]
    assert significance.DEV_DAYS == 2015


def test_report_runs_on_the_logged_trials(tmp_path):
    out = tmp_path / "sig.txt"
    trials = significance.main(out=str(out))
    assert len(trials) == 19
    text = out.read_text()
    assert "Deflated Sharpe of the best candidate" in text and "deflated vs 0.90" in text
    assert trials.loc[trials.hindsight, "universe"].eq("hindsight").all()


def test_compare_table_runs_on_demo_data():
    from config import DEFAULT
    from data import make_demo_data
    from main import compare_table
    from strategies import build_strategy

    data = make_demo_data(list(DEFAULT.WATCHLIST[:6]) + ["SPY"], n_days=900, seed=2)
    full = data.pop("SPY")["Close"]
    bc = full.iloc[260:]
    eq = build_strategy(data, bc, full, DEFAULT.replace(STRATEGY="momentum")).equity
    table = compare_table({"m": eq}, bc)
    assert {"Alpha t (NW)", "p JK-Memmel", "p bootstrap Holm"} <= set(table.index)
    assert pd.notna(table.loc["Sharpe SE", "S&P 500 (SPY)"])
