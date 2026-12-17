"""
Cross-sectional 12-1 momentum on point-in-time S&P 500 membership.

The 20-30 name books in `main.py` are too small to say anything about
momentum: the significance report puts the minimum detectable Sharpe gap near
1.0. This is the standard academic test instead (Jegadeesh & Titman 1993;
Fama-French UMD): at each month end, rank every index member by its return
from 12 months ago to 1 month ago, form equal-weighted decile portfolios, hold
them for a month, and test the winners-minus-losers (WML) spread against the
Fama-French factors and UMD.

The specification below was committed before the study was run on real data:
deciles, equal weights, monthly rebalance, 10 bp per side on traded weight,
2014-01 to 2021-12 (the same development period; the 2022+ holdout stays
closed), delisting return 0 with -30% as a sensitivity.

Known biases, stated up front:
- Yahoo has no history for many names that left the index (acquired or
  bankrupt), so they drop out. The coverage table reports how many.
- A delisted ticker later reused by another company would attach the wrong
  history. Series are only used inside their membership intervals, which
  limits but does not remove this.
- Two share classes (GOOG/GOOGL, etc.) count as two names, as in the index.

Usage:
    python sp500_momentum.py               # downloads once to data/, then reads the snapshot
    python sp500_momentum.py --refresh     # download again
"""
from __future__ import annotations

import argparse
import io
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from stats import ols_newey_west

ROOT = Path(__file__).resolve().parent
MEMBERSHIP = ROOT / "universe_data" / "sp500_membership.csv"
PRICES = ROOT / "data" / "sp500_closes.csv.gz"
FRENCH = ROOT / "data" / "french_monthly.csv"
OUT = ROOT / "results" / "sp500_momentum.txt"
OUT_RETURNS = ROOT / "results" / "sp500_momentum_returns.csv"

DOWNLOAD_START, DOWNLOAD_END = "2012-01-01", "2022-01-01"
TEST_START, TEST_END = "2014-01", "2021-12"   # months whose returns are tested
N_GROUPS = 10
COST_BPS = 10
DELIST_RETURN = 0.0

# Point-in-time ticker -> Yahoo symbol, for renamed companies whose history
# Yahoo keeps under the new ticker. Only renames of the same listed company.
ALIASES = {
    "BRK.B": "BRK-B", "BF.B": "BF-B",
    "FB": "META", "ANTM": "ELV", "ABC": "COR", "RE": "EG",
    "PKI": "RVTY", "WLTW": "WTW", "COG": "CTRA", "FLT": "CPAY", "BLL": "BALL",
    "CTL": "LUMN", "UTX": "RTX", "DWDP": "DD", "KORS": "CPRI", "LB": "BBWI",
    "JEC": "J", "HRS": "LHX", "TMK": "GL", "HCN": "WELL", "SYMC": "GEN",
    "ADS": "BFH", "HFC": "DINO", "NLOK": "GEN", "MMC": "MRSH",
}

FRENCH_URLS = {
    "ff3": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip",
    "mom": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip",
}


# ---------------------------------------------------------------- membership

def load_membership(path: Path = MEMBERSHIP) -> pd.DataFrame:
    m = pd.read_csv(path, comment="#", parse_dates=["start", "end"])
    return m


def membership_matrix(intervals: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Bool (date x ticker): was the ticker in the index at that date's close?"""
    out = pd.DataFrame(False, index=dates, columns=sorted(intervals.ticker.unique()))
    for t, s, e in intervals[["ticker", "start", "end"]].itertuples(index=False):
        inside = (dates >= s) & ((dates < e) if pd.notna(e) else True)
        out.loc[inside, t] = True
    return out


def yahoo_symbol(ticker: str) -> str:
    return ALIASES.get(ticker, ticker.replace(".", "-"))


# ---------------------------------------------------------------- data

def retry_missing(raw: pd.DataFrame, symbols: list[str], start: str, end: str,
                  attempts: int = 3, pause: float = 2.0) -> pd.DataFrame:
    """Fetch symbols the batch download returned nothing for, one at a time.
    Stops early once a full pass recovers nothing."""
    import yfinance as yf

    missing = [s for s in symbols if s not in raw or raw[s].isna().all()]
    found = {}
    for k in range(attempts):
        if k:
            time.sleep(pause)
        before = len(found)
        for s in [s for s in missing if s not in found]:
            try:
                h = yf.Ticker(s).history(start=start, end=end, auto_adjust=True)
            except Exception as e:  # one bad symbol must not stop the rest
                print(f"  {s}: {e}")
                continue
            if "Close" in h and h["Close"].notna().any():
                found[s] = h["Close"].set_axis(pd.to_datetime(h.index).tz_localize(None))
        if len(found) in (before, len(missing)):
            break
    print(f"  individual retry: {len(found)} of {len(missing)} symbols recovered")
    if not found:
        return raw
    return pd.concat([raw.drop(columns=list(found), errors="ignore"), pd.DataFrame(found)], axis=1).sort_index()


def download_closes(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Adjusted daily closes, columns named by point-in-time ticker."""
    import yfinance as yf

    symbols = {t: yahoo_symbol(t) for t in tickers}
    unique = sorted(set(symbols.values()))
    parts = []
    for i in range(0, len(unique), 100):   # batches, to stay under Yahoo's rate limits
        batch = yf.download(unique[i:i + 100], start=start, end=end, auto_adjust=True,
                            progress=False, threads=True, group_by="column")["Close"]
        parts.append(batch if isinstance(batch, pd.DataFrame) else batch.to_frame(unique[i]))
    raw = pd.concat(parts, axis=1)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw = retry_missing(raw, unique, start, end)
    closes = pd.DataFrame({t: raw[s] for t, s in symbols.items() if s in raw}, index=raw.index)
    closes = closes.dropna(axis=1, how="all")
    missing = sorted(set(tickers) - set(closes.columns))
    print(f"  {len(closes.columns)} of {len(tickers)} tickers have Yahoo prices; missing: {' '.join(missing)}")
    return closes


def save_closes(closes: pd.DataFrame, path: Path = PRICES) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    closes.to_csv(path, float_format="%.8g", compression="gzip")


def load_closes(path: Path = PRICES) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True)


def parse_french(raw: str) -> pd.DataFrame:
    """Monthly block of a Ken French CSV (percent -> decimal). The monthly
    block is the first run of rows whose first field is a 6-digit YYYYMM."""
    lines, header, started = [], None, False
    for line in raw.splitlines():
        first = line.split(",")[0].strip()
        if first.isdigit() and len(first) == 6:
            lines.append(line)
            started = True
        elif started:
            break
        elif line.strip().startswith(","):
            header = ["month"] + [c.strip() for c in line.split(",")[1:]]
    df = pd.read_csv(io.StringIO("\n".join(lines)), header=None, names=header, skipinitialspace=True)
    df.index = pd.PeriodIndex(df.pop("month").astype(str), freq="M")
    return df.astype(float) / 100


def download_french() -> pd.DataFrame:
    import requests

    frames = []
    for url in FRENCH_URLS.values():
        z = zipfile.ZipFile(io.BytesIO(requests.get(url, timeout=60).content))
        frames.append(parse_french(z.read(z.namelist()[0]).decode("latin-1")))
    out = pd.concat(frames, axis=1, join="inner")
    out.columns = [c.strip() for c in out.columns]
    return out


# ---------------------------------------------------------------- portfolios

def month_end_prices(closes: pd.DataFrame) -> pd.DataFrame:
    """Last close on or before each month end, only while the series is alive
    (between its first and last valid prices): a series that stops is NaN
    after its last month, not carried forward."""
    alive = closes.ffill().where(closes.bfill().notna())
    return alive.resample("ME").last().to_period("M")


def last_prices(closes: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Each series' last valid close and its date."""
    last_date = closes.apply(pd.Series.last_valid_index)
    last_px = pd.Series({t: closes.at[d, t] for t, d in last_date.items() if pd.notna(d)})
    return last_px, last_date


def momentum_12_1(monthly: pd.DataFrame) -> pd.DataFrame:
    """Formed at the end of month f: P(f-1)/P(f-12) - 1, skipping month f."""
    return monthly.shift(1) / monthly.shift(12) - 1


def forward_returns(monthly: pd.DataFrame, closes: pd.DataFrame,
                    delist_return: float = DELIST_RETURN) -> pd.DataFrame:
    """Return from the end of month f to the end of f+1, indexed by f.

    `month_end_prices` gives a series that stops on day d (in month h) a month-h
    price equal to its last close, so the return for f = h-1 already runs to
    the last close; it is then compounded with `delist_return` (0 assumes a
    cash exit at the last price). Series still trading at the end of the data
    are left alone."""
    fwd = monthly.shift(-1) / monthly - 1
    if delist_return == 0:
        return fwd
    _, last_date = last_prices(closes)
    data_end = closes.index.max()
    for t, d in last_date.items():
        if pd.isna(d) or d >= data_end - pd.Timedelta(days=7):
            continue
        f = pd.Period(d, "M") - 1
        if f in fwd.index and pd.notna(fwd.at[f, t]):
            fwd.at[f, t] = (1 + fwd.at[f, t]) * (1 + delist_return) - 1
    return fwd


@dataclass
class Deciles:
    returns: pd.DataFrame        # month x group (1 = losers ... N = winners), gross
    turnover: pd.DataFrame       # month x group, one-way traded weight
    counts: pd.DataFrame         # names per group


def decile_portfolios(mom: pd.DataFrame, fwd: pd.DataFrame, member: pd.DataFrame,
                      n_groups: int = N_GROUPS) -> Deciles:
    """Equal-weighted groups formed at each month end f from members with a
    momentum score and a forward return. Turnover is |w_target - w_drifted|."""
    months = mom.index.intersection(fwd.index).intersection(member.index)
    rets, turns, counts = {}, {}, {}
    prev = {g: pd.Series(dtype=float) for g in range(1, n_groups + 1)}
    for f in months:
        # a member needs a score and a forward return; a name whose series ended
        # during the month has one (to its last close), so exits are not dropped
        ok = member.loc[f].reindex(mom.columns, fill_value=False) & mom.loc[f].notna() & fwd.loc[f].notna()
        score = mom.loc[f][ok]
        if len(score) < 5 * n_groups:
            continue
        group = pd.qcut(score.rank(method="first"), n_groups, labels=range(1, n_groups + 1))
        rets[f], turns[f], counts[f] = {}, {}, {}
        for g in range(1, n_groups + 1):
            names = group.index[group == g]
            w = pd.Series(1.0 / len(names), index=names)
            r = fwd.loc[f, names]
            rets[f][g] = float((w * r).sum())
            drifted = prev[g]
            turns[f][g] = float(w.sub(drifted, fill_value=0).abs().sum()) if len(drifted) else 1.0
            grown = w * (1 + r)
            prev[g] = grown / grown.sum()
            counts[f][g] = len(names)
    to_df = lambda d: pd.DataFrame.from_dict(d, orient="index").sort_index()  # noqa: E731
    return Deciles(to_df(rets), to_df(turns), to_df(counts))


def wml(dec: Deciles, cost_bps: float = COST_BPS) -> pd.DataFrame:
    """Winners-minus-losers, gross and after costs (both legs pay)."""
    top, bot = dec.returns.columns.max(), dec.returns.columns.min()
    gross = dec.returns[top] - dec.returns[bot]
    cost = cost_bps / 1e4 * (dec.turnover[top] + dec.turnover[bot])
    long_net = dec.returns[top] - cost_bps / 1e4 * dec.turnover[top]
    return pd.DataFrame({"wml_gross": gross, "wml_net": gross - cost, "winners_net": long_net})


# ---------------------------------------------------------------- statistics

def ann_sharpe(r: pd.Series) -> float:
    return float(r.mean() / r.std(ddof=1) * np.sqrt(12))


def factor_regression(y: pd.Series, factors: pd.DataFrame, cols: list[str]) -> dict:
    df = pd.concat([y.rename("y"), factors[cols]], axis=1, join="inner").dropna()
    X = np.column_stack([np.ones(len(df))] + [df[c] for c in cols])
    fit = ols_newey_west(df["y"].to_numpy(), X)
    resid = df["y"].to_numpy() - X @ fit["coef"]
    r2 = 1 - resid.var() / df["y"].var(ddof=0)
    return {"n": len(df), "names": ["alpha"] + cols, "coef": fit["coef"], "t": fit["t"],
            "r2": float(r2), "lags": fit["lags"]}


def coverage(member: pd.DataFrame, monthly: pd.DataFrame) -> pd.DataFrame:
    """Members per year-end month, and how many have a Yahoo price."""
    rows = {}
    for f in member.index:
        if f.month != 12:
            continue
        m = member.loc[f]
        names = m.index[m]
        priced = monthly.reindex(columns=names).loc[f].notna().sum() if f in monthly.index else 0
        rows[f.year] = {"members": len(names), "priced": int(priced)}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out["share"] = out.priced / out.members
    return out


# ---------------------------------------------------------------- report

def run(closes: pd.DataFrame, intervals: pd.DataFrame, delist_return: float = DELIST_RETURN) -> dict:
    monthly = month_end_prices(closes)
    member_daily = membership_matrix(intervals, monthly.index.to_timestamp(how="end").normalize())
    member = member_daily.set_axis(monthly.index)
    fwd = forward_returns(monthly, closes, delist_return)
    mom = momentum_12_1(monthly)
    window = (mom.index >= pd.Period(TEST_START, "M") - 1) & (mom.index <= pd.Period(TEST_END, "M") - 1)
    dec = decile_portfolios(mom[window], fwd[window], member)
    # returns are indexed by holding month (f + 1) from here on
    for frame in (dec.returns, dec.turnover, dec.counts):
        frame.index = frame.index + 1
    return {"deciles": dec, "wml": wml(dec), "coverage": coverage(member, monthly)}


def format_report(res: dict, res_delist: dict, factors: pd.DataFrame, spy: pd.Series) -> str:
    dec, w = res["deciles"], res["wml"]
    lines = ["S&P 500 12-1 momentum deciles, point-in-time membership",
             f"Holding months {w.index.min()} to {w.index.max()} (n = {len(w)}), "
             f"equal weight, {COST_BPS} bp per side on traded weight.", ""]
    cov = res["coverage"]
    lines += ["Coverage (December of each year): index members with a Yahoo price",
              cov.to_string(float_format=lambda x: f"{x:.2f}"), ""]
    lines += ["Decile  mean %/mo  ann. Sharpe  names  turnover/mo"]
    for g in dec.returns.columns:
        r = dec.returns[g]
        lines.append(f"{g:>6}  {100 * r.mean():9.2f}  {ann_sharpe(r):11.2f}  {dec.counts[g].mean():5.0f}"
                     f"  {dec.turnover[g].iloc[1:].mean():11.2f}")
    lines.append("")
    rf = factors["RF"]
    for col, label in [("wml_gross", "WML gross"), ("wml_net", "WML net"), ("winners_net", "Winners net")]:
        r = w[col]
        lines.append(f"{label:<12} mean {100 * r.mean():5.2f}%/mo  ann. Sharpe {ann_sharpe(r):5.2f}")
    spy_m = spy.reindex(w.index)
    lines.append(f"{'SPY':<12} mean {100 * spy_m.mean():5.2f}%/mo  ann. Sharpe {ann_sharpe(spy_m):5.2f}")
    years = len(w) / 12
    se = np.sqrt((1 + ann_sharpe(w['wml_net']) ** 2 / (2 * 12)) / years)
    lines += [f"SE of an annual Sharpe over {years:.0f} years: about {se:.2f}; "
              f"80% power at 5% needs a true Sharpe of about {2.8 * se:.2f}.", ""]

    lines.append("Factor regressions (monthly, Newey-West t in brackets)")
    regs = [
        ("WML gross on UMD", w["wml_gross"], ["Mom"]),
        ("WML gross on FF3 + UMD", w["wml_gross"], ["Mkt-RF", "SMB", "HML", "Mom"]),
        ("Winners net - RF on FF3 + UMD", w["winners_net"] - rf.reindex(w.index), ["Mkt-RF", "SMB", "HML", "Mom"]),
    ]
    for label, y, cols in regs:
        fit = factor_regression(y, factors, cols)
        parts = [f"{n} {c * (1200 if n == 'alpha' else 1):+.2f}{'%/yr' if n == 'alpha' else ''} [{t:+.1f}]"
                 for n, c, t in zip(fit["names"], fit["coef"], fit["t"], strict=True)]
        lines.append(f"  {label} (n={fit['n']}, R2 {fit['r2']:.2f}): " + ", ".join(parts))
    corr = w["wml_gross"].corr(factors["Mom"].reindex(w.index))
    lines += [f"  Correlation of WML gross with UMD: {corr:.2f}", ""]

    wd = res_delist["wml"]
    lines += ["Sensitivity: names whose price series ends earn -30% on exit",
              f"  WML gross mean {100 * wd['wml_gross'].mean():.2f}%/mo, Sharpe {ann_sharpe(wd['wml_gross']):.2f}"
              f" (base {ann_sharpe(w['wml_gross']):.2f})"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--refresh", action="store_true", help="download prices and factors again")
    args = ap.parse_args(argv)
    intervals = load_membership()
    if args.refresh or not PRICES.exists():
        tickers = sorted(intervals.ticker.unique()) + ["SPY"]
        print(f"downloading {len(tickers)} tickers from Yahoo ...")
        save_closes(download_closes(tickers, DOWNLOAD_START, DOWNLOAD_END))
    if args.refresh or not FRENCH.exists():
        download_french().to_csv(FRENCH)
    closes = load_closes()
    factors = pd.read_csv(FRENCH, index_col=0)
    factors.index = pd.PeriodIndex(factors.index, freq="M")
    spy = month_end_prices(closes[["SPY"]])["SPY"].pct_change()
    stocks = closes.drop(columns="SPY")
    res = run(stocks, intervals)
    res_delist = run(stocks, intervals, delist_return=-0.30)
    text = format_report(res, res_delist, factors, spy)
    OUT.write_text(text)
    out = res["wml"].join(res["deciles"].returns.add_prefix("D"))
    out.index = out.index.astype(str)
    out.to_csv(OUT_RETURNS, float_format="%.6g")
    print(text)


if __name__ == "__main__":
    main()
