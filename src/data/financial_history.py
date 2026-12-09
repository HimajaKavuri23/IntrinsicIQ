"""
IntrinsicIQ V2 - Historical Earnings Intelligence

Constructs historical earnings and profitability profiles
using point-in-time financial statements.
"""

import numpy as np
import pandas as pd

from src.data.point_in_time import (
    build_financial_snapshot,
)


def build_financial_history(
    ticker,
    as_of_date,
    lookback_years=5
):

    as_of_date = pd.Timestamp(as_of_date)

    dates = [
        as_of_date - pd.DateOffset(months=3 * i)
        for i in range(lookback_years * 4 + 1)
    ]

    records = []

    for date in sorted(dates):

        snapshot = build_financial_snapshot(
            ticker,
            date
        )

        if snapshot is not None:
            records.append(snapshot)

    if not records:
        return pd.DataFrame()

    history = pd.DataFrame(records)

    history = (
        history.sort_values("Observation_Date")
        .drop_duplicates(
            subset=["Income_Period_End"],
            keep="last"
        )
        .reset_index(drop=True)
    )

    assert (
        history["Income_Filing_Date"]
        < history["Observation_Date"]
    ).all()

    assert (
        history["Equity_Filing_Date"]
        < history["Observation_Date"]
    ).all()

    assert (
        history["Observation_Date"] <= as_of_date
    ).all()

    return history


def calculate_annual_growth(history):

    rows = []

    for _, current in history.iterrows():

        target_date = (
            current["Income_Period_End"]
            - pd.DateOffset(years=1)
        )

        candidates = history[
            history["Income_Period_End"]
            < current["Income_Period_End"]
        ].copy()

        if candidates.empty:
            continue

        candidates["Date_Difference"] = (
            candidates["Income_Period_End"]
            - target_date
        ).abs().dt.days

        candidates = candidates[
            candidates["Date_Difference"] <= 15
        ]

        if candidates.empty:
            continue

        previous = candidates.sort_values(
            "Date_Difference"
        ).iloc[0]

        previous_income = previous["TTM_Net_Income"]
        current_income = current["TTM_Net_Income"]

        # Conventional percentage growth is not
        # meaningful with nonpositive base earnings.

        if previous_income <= 0:
            continue

        growth = (
            current_income / previous_income - 1
        )

        rows.append({
            "Period_End": current["Income_Period_End"],
            "Earnings_Growth_YoY": growth
        })

    return pd.DataFrame(rows)


def calculate_earnings_profile(
    ticker,
    as_of_date,
    lookback_years=5
):

    as_of_date = pd.Timestamp(as_of_date)

    history = build_financial_history(
        ticker,
        as_of_date,
        lookback_years
    )

    if len(history) < 8:
        return None

    current = build_financial_snapshot(
        ticker,
        as_of_date
    )

    if current is None:
        return None

    income = history["TTM_Net_Income"]

    valid_roe = history["ROE"].replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    growth = calculate_annual_growth(history)

    if len(growth) < 4 or valid_roe.empty:
        return None

    growth_values = growth["Earnings_Growth_YoY"]

    latest_growth = np.nan

    current_growth = growth[
        growth["Period_End"]
        == current["Income_Period_End"]
    ]

    if not current_growth.empty:
        latest_growth = current_growth.iloc[-1][
            "Earnings_Growth_YoY"
        ]

    mean_income = income.mean()

    earnings_volatility = (
        income.std() / abs(mean_income)
        if abs(mean_income) > 0
        else np.nan
    )

    return {
        "Ticker": ticker,
        "Observation_Date": as_of_date,

        "Current_TTM_Income":
            current["TTM_Net_Income"],

        "Current_Book_Equity":
            current["Book_Equity"],

        "Current_ROE":
            current["ROE"],

        "Median_Historical_Income":
            float(income.median()),

        "Mean_Historical_Income":
            float(mean_income),

        "Median_Historical_ROE":
            float(valid_roe.median()),

        "Mean_Historical_ROE":
            float(valid_roe.mean()),

        "Latest_Earnings_Growth":
            float(latest_growth),

        "Median_Earnings_Growth":
            float(growth_values.median()),

        "Mean_Earnings_Growth":
            float(growth_values.mean()),

        "Earnings_Growth_Volatility":
            float(growth_values.std()),

        "Earnings_Volatility":
            float(earnings_volatility),

        "Positive_Earnings_Pct":
            float((income > 0).mean() * 100),

        "Financial_Observations":
            len(history),

        "Growth_Observations":
            len(growth),

        "Latest_Income_Filing_Date":
            current["Income_Filing_Date"],

        "Latest_Equity_Filing_Date":
            current["Equity_Filing_Date"],
    }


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
        "2020-01-01",
        "2023-01-01",
        "2025-01-01",
    ]

    results = []

    for ticker in tickers:

        print(f"Processing {ticker}...")

        for date in dates:

            profile = calculate_earnings_profile(
                ticker,
                date
            )

            if profile is not None:
                results.append(profile)

    if not results:
        raise RuntimeError(
            "No historical earnings profiles generated."
        )

    df = pd.DataFrame(results)

    columns = [
        "Ticker",
        "Observation_Date",
        "Current_ROE",
        "Median_Historical_ROE",
        "Latest_Earnings_Growth",
        "Median_Earnings_Growth",
        "Earnings_Growth_Volatility",
        "Earnings_Volatility",
        "Positive_Earnings_Pct",
        "Financial_Observations",
    ]

    print("\nHISTORICAL EARNINGS PROFILES\n")

    print(
        df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nCOVERAGE BY COMPANY")

    print(df.groupby("Ticker").size())

    print("\nMISSING VALUES")

    print(df.isna().sum())

    assert (
        df["Latest_Income_Filing_Date"]
        < df["Observation_Date"]
    ).all()

    assert (
        df["Latest_Equity_Filing_Date"]
        < df["Observation_Date"]
    ).all()

    print("\nTotal earnings profiles:", len(df))

    print(
        "\nHistorical earnings date validation passed."
    )