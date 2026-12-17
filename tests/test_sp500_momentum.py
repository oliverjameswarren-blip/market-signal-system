import numpy as np
import pandas as pd
import pytest

import sp500_momentum as sm

FRENCH_SAMPLE = """This file was created by CMPT_ME_BEME_RETS using the 202510 CRSP database.

,Mkt-RF,SMB,HML,RF
201401,  -3.32,   0.87,  -2.08,   0.00
201402,   4.65,   0.34,  -0.31,   0.00

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
2014,  11.71,  -7.86,  -1.45,   0.02
"""


def _closes(n_stocks=60, start="2011-06-01", end="2021-12-31", drift_sd=0.0, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    drift = rng.normal(0, drift_sd, n_stocks)          # persistent per-stock drift
    r = rng.normal(drift, 0.015, (len(dates), n_stocks))
    px = 100 * np.exp(np.cumsum(r, axis=0))
    return pd.DataFrame(px, index=dates, columns=[f"S{i:02d}" for i in range(n_stocks)])


def _all_members(closes):
    return pd.DataFrame({"ticker": closes.columns, "start": pd.Timestamp("2011-01-01"), "end": pd.NaT})


def test_parse_french_reads_monthly_block_only():
    df = sm.parse_french(FRENCH_SAMPLE)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert len(df) == 2
    assert df.loc[pd.Period("2014-02", "M"), "Mkt-RF"] == pytest.approx(0.0465)


def test_membership_matrix_respects_interval_ends():
    iv = pd.DataFrame({"ticker": ["A", "B"], "start": pd.to_datetime(["2014-01-01", "2014-03-15"]),
                       "end": pd.to_datetime(["2014-03-15", None])})
    dates = pd.to_datetime(["2014-01-31", "2014-03-14", "2014-03-15", "2014-04-30"])
    m = sm.membership_matrix(iv, pd.DatetimeIndex(dates))
    assert m["A"].tolist() == [True, True, False, False]
    assert m["B"].tolist() == [False, False, True, True]


def test_yahoo_symbol_maps_share_classes_and_renames():
    assert sm.yahoo_symbol("BRK.B") == "BRK-B"
    assert sm.yahoo_symbol("FB") == "META"
    assert sm.yahoo_symbol("AAPL") == "AAPL"


def test_month_end_prices_stop_after_last_close():
    c = _closes(3)
    c.loc["2015-06-10":, "S00"] = np.nan
    m = sm.month_end_prices(c)
    assert m.at[pd.Period("2015-06", "M"), "S00"] == c["S00"].dropna().iloc[-1]
    assert m.loc[pd.Period("2015-07", "M"):, "S00"].isna().all()


def test_delisting_return_applies_to_final_month_only():
    c = _closes(3)
    c.loc["2015-06-10":, "S00"] = np.nan
    m = sm.month_end_prices(c)
    base = sm.forward_returns(m, c)
    hit = sm.forward_returns(m, c, delist_return=-0.30)
    f = pd.Period("2015-05", "M")
    assert (1 + hit.at[f, "S00"]) == pytest.approx((1 + base.at[f, "S00"]) * 0.7)
    pd.testing.assert_frame_equal(hit.drop(index=f), base.drop(index=f))
    pd.testing.assert_series_equal(hit["S01"], base["S01"])


def test_signal_and_groups_do_not_use_future_prices():
    c = _closes(60, seed=1)
    f = pd.Period("2016-05", "M")
    m_full, m_cut = sm.month_end_prices(c), sm.month_end_prices(c.loc[: f.end_time])
    mom_full, mom_cut = sm.momentum_12_1(m_full), sm.momentum_12_1(m_cut)
    pd.testing.assert_series_equal(mom_full.loc[f], mom_cut.loc[f])


def test_turnover_is_zero_when_prices_do_not_move():
    c = _closes(60, seed=2)
    m = sm.month_end_prices(c)
    mom = pd.DataFrame(np.tile(np.arange(60.0), (len(m), 1)), index=m.index, columns=m.columns)
    fwd = pd.DataFrame(0.0, index=m.index, columns=m.columns)
    member = pd.DataFrame(True, index=m.index, columns=m.columns)
    dec = sm.decile_portfolios(mom, fwd, member)
    assert dec.turnover.iloc[0].eq(1.0).all()
    assert dec.turnover.iloc[1:].abs().max().max() == pytest.approx(0.0)
    assert dec.counts.iloc[0].eq(6).all()


def test_wml_finds_planted_momentum_and_not_noise():
    """Persistent per-stock drift is what cross-sectional momentum exploits; with
    no drift the spread should be indistinguishable from zero."""
    def t_stat(drift_sd):
        c = _closes(200, drift_sd=drift_sd, seed=3)
        w = sm.run(c, _all_members(c))["wml"]["wml_gross"]
        return w.mean() / w.std(ddof=1) * np.sqrt(len(w))
    assert t_stat(0.002) > 5
    assert abs(t_stat(0.0)) < 3


def test_run_covers_the_test_window_and_report_formats():
    c = _closes(120, seed=4)
    iv = _all_members(c)
    res = sm.run(c, iv)
    w = res["wml"]
    assert w.index.min() == pd.Period(sm.TEST_START, "M")
    assert w.index.max() == pd.Period(sm.TEST_END, "M")
    months = pd.period_range("2011-01", "2022-01", freq="M")
    rng = np.random.default_rng(0)
    factors = pd.DataFrame(rng.normal(0, 0.03, (len(months), 5)), index=months,
                           columns=["Mkt-RF", "SMB", "HML", "RF", "Mom"])
    spy = sm.month_end_prices(c[["S00"]])["S00"].pct_change()
    text = sm.format_report(res, sm.run(c, iv, delist_return=-0.3), factors, spy)
    assert "WML net" in text and "Correlation of WML gross with UMD" in text


def test_download_retries_symbols_the_batch_dropped(monkeypatch):
    yf = pytest.importorskip("yfinance")
    dates = pd.bdate_range("2014-01-01", periods=3)

    def fake_download(symbols, **kwargs):       # the batch loses BBB and CCC
        return pd.concat({"Close": pd.DataFrame({"AAA": [1.0, 2.0, 3.0], "BBB": np.nan}, index=dates)}, axis=1)

    class FakeTicker:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, **kwargs):
            if self.symbol == "BBB":
                return pd.DataFrame({"Close": [4.0, 5.0, 6.0]}, index=dates.tz_localize("America/New_York"))
            return pd.DataFrame()

    monkeypatch.setattr(yf, "download", fake_download)
    monkeypatch.setattr(yf, "Ticker", FakeTicker)
    monkeypatch.setattr(sm.time, "sleep", lambda s: None)
    closes = sm.download_closes(["AAA", "BBB", "CCC"], "2014-01-01", "2014-01-07")
    assert list(closes.columns) == ["AAA", "BBB"]
    assert closes["BBB"].tolist() == [4.0, 5.0, 6.0]
    assert closes.index.equals(dates) and closes.index.tz is None
