"""
IntrinsicIQ V2 - Historical Beta and Cost of Equity Engine

Estimates company-specific historical systematic risk
using information available before each valuation date.
"""

import numpy as np
import pandas as pd

from src.data.market_history import fetch_market_history


def calculate_historical_beta(
    stock_data,
    benchmark_data,
    as_of_date,
    lookback_days=252,
    minimum_observations=126
):

    as_of_date = pd.Timestamp(as_of_date)

    stock = stock_data.loc[
        stock_data["Date"] < as_of_date,
        ["Date", "Daily_Return"]
    ].copy()

    benchmark = benchmark_data.loc[
        benchmark_data["Date"] < as_of_date,
        ["Date", "Daily_Return"]
    ].copy()

    aligned = stock.merge(
        benchmark,
        on="Date",
        suffixes=("_Stock", "_Market")
    )

    aligned = (
        aligned.dropna()
        .sort_values("Date")
        .tail(lookback_days)
    )

    if len(aligned) < minimum_observations:
        return None

    stock_returns = aligned["Daily_Return_Stock"]
    market_returns = aligned["Daily_Return_Market"]

    market_variance = market_returns.var()

    if market_variance <= 0:
        return None

    covariance = stock_returns.cov(market_returns)

    beta = covariance / market_variance

    correlation = stock_returns.corr(market_returns)

    return {
        "Beta": float(beta),
        "Market_Correlation": float(correlation),
        "Beta_R2": float(correlation ** 2),
        "Observations": len(aligned),
        "Window_Start": aligned["Date"].min(),
        "Window_End": aligned["Date"].max(),
    }


def calculate_cost_of_equity(
    beta,
    risk_free_rate,
    equity_risk_premium=0.05
):

    if not np.isfinite(
        [beta, risk_free_rate, equity_risk_premium]
    ).all():
        raise ValueError("Invalid CAPM inputs.")

    return float(
        risk_free_rate + beta * equity_risk_premium
    )


if __name__ == "__main__":

    tickers = [
        "AAPL",
        "MSFT",
        "AMZN",
        "JPM",
        "WMT",
        "PG",
        "KO",
        "XOM",
        "CVX",
    ]

    dates = [
        "2018-01-01",
        "2020-01-01",
        "2022-01-01",
        "2024-01-01",
        "2025-01-01",
    ]

    benchmark = fetch_market_history(
        "SPY",
        start="2015-01-01",
        end="2026-01-01"
    )

    results = []

    for ticker in tickers:

        print(f"Processing {ticker}...")

        stock = fetch_market_history(
            ticker,
            start="2015-01-01",
            end="2026-01-01"
        )

        for date in dates:

            result = calculate_historical_beta(
                stock,
                benchmark,
                date
            )

            if result is None:
                continue

            results.append({
                "Ticker": ticker,
                "Observation_Date": pd.Timestamp(date),
                **result
            })

    df = pd.DataFrame(results)

    if df.empty:
        raise RuntimeError("No beta estimates generated.")

    assert (
        df["Window_End"] < df["Observation_Date"]
    ).all()

    assert np.isfinite(df["Beta"]).all()

    print("\nHISTORICAL BETA ESTIMATES\n")

    print(df.round(4).to_string(index=False))

    print("\nBETA SUMMARY BY COMPANY\n")

    print(
        df.groupby("Ticker")["Beta"]
        .agg(["mean", "min", "max", "std"])
        .round(4)
        .to_string()
    )

    print("\nTotal observations:", len(df))

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nHistorical beta validation passed.")