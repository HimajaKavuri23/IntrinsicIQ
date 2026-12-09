"""
IntrinsicIQ — Historical Market Capitalization
ISE 537 Final Project
"""

import numpy as np
import pandas as pd

from src.data.historical_fundamentals import (
    fetch_company_facts,
    extract_financial_metric,
    available_as_of,
)

from src.data.market_history import fetch_market_history


def historical_shares_outstanding(ticker, as_of_date):

    facts = fetch_company_facts(ticker)

    shares = extract_financial_metric(
        facts,
        metric="EntityCommonStockSharesOutstanding",
        unit="shares",
        taxonomy="dei"
    )

    available = available_as_of(shares, as_of_date)

    if available.empty:
        return None

    latest = available.sort_values(
        ["end", "filed"]
    ).iloc[-1]

    return {
        "Shares_Outstanding": float(latest["val"]),
        "Shares_Period_End": latest["end"],
        "Shares_Filing_Date": latest["filed"],
    }


def calculate_market_cap(ticker, as_of_date, market_data):

    as_of_date = pd.Timestamp(as_of_date)

    shares = historical_shares_outstanding(
        ticker, as_of_date
    )

    if shares is None:
        return None

    available_prices = market_data[
        market_data["Date"] < as_of_date
    ]

    if available_prices.empty:
        return None

    latest_price = available_prices.iloc[-1]

    price_date = latest_price["Date"]

    # Yahoo Finance closing prices are split-adjusted.
    # Convert historical reported shares to the same basis.
    subsequent_splits = market_data[
        (
            market_data["Date"]
            > shares["Shares_Period_End"]
        )
        & (market_data["Stock Splits"] > 0)
    ]

    split_factor = (
        subsequent_splits["Stock Splits"].prod()
        if not subsequent_splits.empty
        else 1.0
    )

    adjusted_shares = (
        shares["Shares_Outstanding"] * split_factor
    )

    close_price = float(latest_price["Close"])

    market_cap = close_price * adjusted_shares

    return {
        "Ticker": ticker,
        "Observation_Date": as_of_date,
        "Price_Date": price_date,
        "Close_Price": close_price,
        "Reported_Shares": shares["Shares_Outstanding"],
        "Split_Factor": split_factor,
        "Adjusted_Shares": adjusted_shares,
        "Market_Cap": market_cap,
        "Shares_Period_End": shares["Shares_Period_End"],
        "Shares_Filing_Date": shares["Shares_Filing_Date"],
    }


if __name__ == "__main__":

    ticker = "AAPL"

    market_data = fetch_market_history(
        ticker,
        start="2015-01-01",
        end="2026-12-06"
    )

    dates = [
        "2018-01-01",
        "2019-01-01",
        "2020-01-01",
        "2021-01-01",
        "2022-01-01",
        "2023-01-01",
        "2024-01-01",
        "2025-01-01",
    ]

    results = []

    for date in dates:

        result = calculate_market_cap(
            ticker,
            date,
            market_data
        )

        if result is not None:
            results.append(result)

    df = pd.DataFrame(results)

    print("\nHISTORICAL MARKET CAPITALIZATION\n")
    print(df.to_string(index=False))

    print("\nMissing values:")
    print(df.isna().sum())

    assert (
        df["Shares_Filing_Date"]
        < df["Observation_Date"]
    ).all()

    assert (
        df["Price_Date"]
        < df["Observation_Date"]
    ).all()

    print("\nHistorical date validation passed.")