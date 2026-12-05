"""
IntrinsicIQ — Historical Market Data Engine
ISE 537 Final Project
"""

import pandas as pd
import yfinance as yf


def fetch_market_history(
    ticker,
    start="2015-01-01",
    end="2026-01-01"
):
    stock = yf.Ticker(ticker)

    df = stock.history(
        start=start,
        end=end,
        auto_adjust=False
    )

    if df.empty:
        raise ValueError(
            f"No market data available for {ticker}"
        )

    df = df.reset_index()

    df["Date"] = pd.to_datetime(
        df["Date"]
    ).dt.tz_localize(None)

    df = df.sort_values("Date")

    df = df.drop_duplicates(subset=["Date"])

    df["Ticker"] = ticker

    df["Daily_Return"] = df["Adj Close"].pct_change()

    return df.reset_index(drop=True)


def fetch_multiple_stocks(
    tickers,
    start="2015-01-01",
    end="2026-01-01"
):
    datasets = []

    for ticker in tickers:
        print(f"Downloading {ticker}...")

        df = fetch_market_history(
            ticker,
            start,
            end
        )

        datasets.append(df)

    return pd.concat(
        datasets,
        ignore_index=True
    )


if __name__ == "__main__":

    data = fetch_market_history("AAPL")

    print(data.head())
    print("\nTotal observations:", len(data))
    print("\nMissing values:")
    print(data.isna().sum())