import pandas as pd

import significance


def _log(tmp_path):
    """The committed log, plus rows from a logged commit if it has none yet (copies of
    the v0.1 non-hindsight rows), so the report always has candidates."""
    log = pd.read_csv("results/experiments.csv")
    if "git" not in log or log["git"].dropna().isin(["n/a"]).all():
        extra = log[pd.to_datetime(log["time"]) >= significance.HINDSIGHT_RUNS_BEFORE].copy()
        extra["time"], extra["git"] = "2026-12-17 12:00", "abc1234"
        log = pd.concat([log, extra])
    path = tmp_path / "log.csv"
    log.to_csv(path, index=False)
    return str(path)


def test_deflation_never_uses_n_eff_with_the_cross_trial_variance(tmp_path):
    trials = significance.main(log_path=_log(tmp_path), out=str(tmp_path / "s.txt"))
    table = significance.dsr_table(trials, "dev Sharpe", 19, 0.31)
    assert table.loc[table.N < 19, "method"].str.contains("var 1/n").all()


def test_report_runs_on_the_logged_trials(tmp_path):
    out = tmp_path / "sig.txt"
    trials = significance.main(log_path=_log(tmp_path), out=str(out))
    assert len(trials) >= 19
    assert trials.current.sum() >= 6
    assert not (trials["name"] == "backtest").any()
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
