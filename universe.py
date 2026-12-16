"""
Point-in-time universe: the stocks that were actually in the Dow Jones
Industrial Average on each trading day.

Why this matters: testing on a list of today's large caps (config.WATCHLIST)
builds hindsight into the backtest, because we already know those firms went
on to do well. Here the strategy may only open a position in a stock that was
a Dow member on that day, and must sell a stock once it leaves the index.

Source: Wikipedia, "Historical components of the Dow Jones Industrial Average"
(effective date of each change), checked 18 Nov 2026.

Timing: membership is read at the close of day t, so a stock added on its
effective date can first be bought at the next open, and a removed stock is
sold at the next open after its removal. Index changes are announced in
advance, so nothing here uses information that wasn't public at the time.
"""
import pandas as pd

# Trading starts here: earlier members (Alcoa, Bank of America, HP, Kraft) left
# before 2014, and old Alcoa's prices aren't available under its 2013 ticker.
TRADING_START = "2014-01-01"

# The 30 members after the 23 Sep 2013 change, valid until the next change below.
BASE_DATE = "2013-09-23"
BASE_MEMBERS = [
    "MMM", "AXP", "BA", "CAT", "CVX", "CSCO", "DD", "DIS", "GE", "GS",
    "HD", "IBM", "INTC", "JNJ", "JPM", "KO", "MCD", "MRK", "MSFT", "NKE",
    "PFE", "PG", "T", "TRV", "UNH", "RTX", "V", "VZ", "WMT", "XOM",
]
# Ticker notes:
#   "DD"  = E.I. du Pont until 31 Aug 2017, then DowDuPont (index change on
#           1 Sep 2017). Yahoo's DD series runs continuously through the merger,
#           so the slot keeps one ticker until DowDuPont leaves on 2 Apr 2019.
#   "RTX" = United Technologies until it became Raytheon Technologies (index
#           change on 6 Apr 2020); Yahoo's RTX series is the same company line.

# (effective date, added, removed). Lineage-only renames are noted, not listed.
CHANGES = [
    ("2015-03-19", ["AAPL"], ["T"]),
    # 2017-09-01: DuPont -> DowDuPont (same "DD" series, see above)
    ("2018-06-26", ["WBA"], ["GE"]),
    ("2019-04-02", ["DOW"], ["DD"]),
    # 2020-04-06: United Technologies -> Raytheon Technologies (same "RTX" series)
    ("2020-08-31", ["AMGN", "HON", "CRM"], ["XOM", "PFE", "RTX"]),
    # Holdout-period changes (2022 onwards); only used if the holdout is revealed.
    ("2024-02-26", ["AMZN"], ["WBA"]),
    ("2024-11-08", ["NVDA", "SHW"], ["INTC", "DOW"]),
    ("2026-06-29", ["GOOGL"], ["VZ"]),  # source doesn't state the share class: check before using
]

# Members whose price history isn't available from the free data source.
# Walgreens was taken private in 2025 and Yahoo no longer serves its history,
# so it can't be traded here (member 26 Jun 2018 to 25 Feb 2024). Leaving out a
# stock that fell over 2018-21 can only flatter the results slightly.
NO_FREE_DATA = {"WBA": "taken private in 2025; Yahoo no longer serves its price history"}

ALL_TICKERS = sorted(set(BASE_MEMBERS) | {t for _, added, removed in CHANGES for t in added + removed})


def membership_intervals():
    """ticker -> list of (first member day, first non-member day or None)."""
    start = {t: pd.Timestamp(BASE_DATE) for t in BASE_MEMBERS}
    out = {}
    for date, added, removed in CHANGES:
        d = pd.Timestamp(date)
        for t in removed:
            out.setdefault(t, []).append((start.pop(t), d))
        for t in added:
            start[t] = d
    for t, s in start.items():
        out.setdefault(t, []).append((s, None))
    return out


def membership_mask(dates, tickers):
    """True where the ticker was a Dow member on that day (and on or after TRADING_START)."""
    dates = pd.DatetimeIndex(dates)
    mask = pd.DataFrame(False, index=dates, columns=list(tickers))
    for t, spans in membership_intervals().items():
        if t not in mask.columns:
            continue
        for a, b in spans:
            on = dates >= a if b is None else (dates >= a) & (dates < b)
            mask.loc[on, t] = True
    mask.loc[dates < pd.Timestamp(TRADING_START)] = False
    return mask


def check():
    """Sanity checks: exactly 30 members on every day the index existed in this window."""
    days = pd.bdate_range("2013-09-23", "2026-11-01")
    counts = membership_mask(days, ALL_TICKERS + []).sum(axis=1)
    raw = pd.DataFrame(False, index=days, columns=ALL_TICKERS)
    for t, spans in membership_intervals().items():
        for a, b in spans:
            raw.loc[(days >= a) & ((days < b) if b is not None else True), t] = True
    bad = raw.sum(axis=1)[raw.sum(axis=1) != 30]
    return counts, bad


if __name__ == "__main__":
    _, bad = check()
    print("Days without exactly 30 members:", len(bad))
    for t, spans in sorted(membership_intervals().items()):
        print(f"  {t:5s} " + "; ".join(f"{a.date()} to {(b - pd.Timedelta(days=1)).date() if b is not None else 'now'}" for a, b in spans))
