"""
"Alternative data": news sentiment and insider buying.
Used as filters in the live scanner, NOT in the backtest (we don't have
reliable point-in-time history of these - using today's news to judge a
2018 trade would be look-ahead bias).
"""
import numpy as np
import pandas as pd

YAHOO_RSS = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={t}&region=US&lang=en-US"


def news_sentiment(ticker, max_items=15):
    """Average VADER sentiment of recent headlines: -1 (very negative) to +1."""
    try:
        import feedparser
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        feed = feedparser.parse(YAHOO_RSS.format(t=ticker))
        headlines = [e.title for e in feed.entries[:max_items]]
        if not headlines:
            return None, []
        analyser = SentimentIntensityAnalyzer()
        scores = [analyser.polarity_scores(h)["compound"] for h in headlines]
        return float(np.mean(scores)), headlines
    except Exception as e:
        print(f"  ! news unavailable for {ticker}: {e}")
        return None, []


def insider_buying(ticker, days=90):
    """Total $ value of open-market PURCHASES by company insiders (directors,
    executives) in the last `days` days, from SEC Form 4 data via yfinance.
    Insiders sell for many reasons, but they usually buy for one: they think
    the stock is cheap."""
    try:
        import yfinance as yf
        tx = yf.Ticker(ticker).insider_transactions
        if tx is None or tx.empty:
            return 0.0
        text = tx.get("Text", pd.Series("", index=tx.index)).fillna("").str.lower()
        dates = pd.to_datetime(tx.get("Start Date"), errors="coerce")
        recent = dates >= pd.Timestamp.today() - pd.Timedelta(days=days)
        buys = tx[text.str.contains("purchase") & recent]
        return float(pd.to_numeric(buys.get("Value"), errors="coerce").fillna(0).sum())
    except Exception as e:
        print(f"  ! insider data unavailable for {ticker}: {e}")
        return 0.0
