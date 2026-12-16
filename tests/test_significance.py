import pandas as pd

import significance


def test_deflation_never_uses_n_eff_with_the_cross_trial_variance():
    trials = significance.main(out="/dev/null")
    table = significance.dsr_table(trials, "dev Sharpe", 19, 0.31)
    assert table.loc[table.N < 19, "method"].str.contains("var 1/n").all()


def test_report_runs_on_the_logged_trials(tmp_path):
    out = tmp_path / "sig.txt"
    trials = significance.main(out=str(out))
    assert len(trials) == 19
    text = out.read_text()
    assert "Deflated Sharpe of the best candidate" in text and "Holm-adjusted" in text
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
    assert {"Alpha t (NW)", "p JK-Memmel Holm", "p bootstrap Holm", "Sharpe SE (HAC)"} <= set(table.index)
    assert pd.notna(table.loc["Sharpe SE", "S&P 500 (SPY)"])
