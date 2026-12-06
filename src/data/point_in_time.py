"""
IntrinsicIQ — Point-in-Time Financial Data Engine
ISE 537 Final Project

Constructs historical financial snapshots using
only publicly available financial information.
"""

import pandas as pd
import numpy as np

from src.data.historical_fundamentals import (
    fetch_company_facts,
    extract_financial_metric,
    available_as_of,
)


def latest_balance_sheet(metric_df, as_of_date):
    available = available_as_of(metric_df, as_of_date)

    if available.empty:
        return None

    available = available.sort_values(["end", "filed"])

    return available.iloc[-1]


def trailing_net_income(income_df, as_of_date):
    available = available_as_of(income_df, as_of_date)

    if available.empty:
        return np.nan

    available = available.dropna(subset=["start"]).copy()

    available["duration"] = (
        available["end"] - available["start"]
    ).dt.days

    # Keep the latest available version of each period.
    available = (
        available.sort_values("filed")
        .drop_duplicates(
            subset=["start", "end"],
            keep="last"
        )
    )

    # Identify annual and year-to-date observations.
    annual = available[
        available["duration"].between(350, 380)
    ]

    if annual.empty:
        return np.nan

    latest_annual = annual.sort_values("end").iloc[-1]

    interim = available[
        (available["end"] > latest_annual["end"])
        & (available["duration"].between(75, 290))
        & (
            available["start"]
            == latest_annual["end"] + pd.Timedelta(days=1)
        )
    ]

    if interim.empty:
        return float(latest_annual["val"])

    current_ytd = interim.sort_values("end").iloc[-1]

    # Find the corresponding prior-year YTD period.
    prior_ytd = available[
        (available["start"] == latest_annual["start"])
        & (
            (
                available["duration"]
                - current_ytd["duration"]
            ).abs() <= 8
        )
        & (available["end"] < latest_annual["end"])
    ]

    if prior_ytd.empty:
        return np.nan

    previous_ytd = prior_ytd.sort_values("filed").iloc[-1]

    # TTM = last fiscal year + current YTD - prior YTD.
    ttm_income = (
        latest_annual["val"]
        + current_ytd["val"]
        - previous_ytd["val"]
    )

    return float(ttm_income)


def build_financial_snapshot(ticker, as_of_date):
    facts = fetch_company_facts(ticker)

    equity_df = extract_financial_metric(
        facts,
        "StockholdersEquity"
    )

    income_df = extract_financial_metric(
        facts,
        "NetIncomeLoss"
    )

    equity_record = latest_balance_sheet(
        equity_df,
        as_of_date
    )

    if equity_record is None:
        return None

    book_equity = float(equity_record["val"])

    net_income = trailing_net_income(
        income_df,
        as_of_date
    )

    roe = (
        net_income / book_equity
        if book_equity > 0
        else np.nan
    )

    return {
        "Ticker": ticker,
        "Observation_Date": pd.Timestamp(as_of_date),
        "Book_Equity": book_equity,
        "TTM_Net_Income": net_income,
        "ROE": roe,
        "Equity_Period_End": equity_record["end"],
        "Equity_Filing_Date": equity_record["filed"],
    }


if __name__ == "__main__":

    dates = [
    "2023-01-01",
    "2023-04-01",
    "2023-07-01",
    "2023-10-01",
    "2024-01-01",
    "2024-04-01",
    "2024-07-01",
    "2024-10-01",
    "2025-01-01",
    "2025-04-01",
    "2025-07-01",
    "2025-10-01",
]

    snapshots = []

    for date in dates:
        snapshot = build_financial_snapshot(
            "AAPL",
            date
        )

        if snapshot is not None:
            snapshots.append(snapshot)

    df = pd.DataFrame(snapshots)

    print("\nHISTORICAL FINANCIAL SNAPSHOTS\n")
    print(df.to_string(index=False))

    print("\nMissing values:")
    print(df.isna().sum())

    assert (
        df["Equity_Filing_Date"]
        < df["Observation_Date"]
    ).all()

    print("\nEquity filing-date validation passed.")