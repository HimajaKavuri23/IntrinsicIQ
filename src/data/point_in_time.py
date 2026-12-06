"""
IntrinsicIQ - Point-in-Time Financial Data Engine
ISE 537 Final Project

Constructs historical financial snapshots with
accounting reconciliation and filing-date provenance.
"""

import pandas as pd
import numpy as np

from src.data.historical_fundamentals import (
    fetch_company_facts,
    extract_financial_metric,
    available_as_of,
)

from src.data.equity_resolver import (
    resolve_parent_equity,
)


def latest_balance_sheet(metric_df, as_of_date):

    available = available_as_of(
        metric_df, as_of_date
    )

    if available.empty:
        return None

    return available.sort_values(
        ["end", "filed"]
    ).iloc[-1]


def trailing_income_details(income_df, as_of_date):

    available = available_as_of(
        income_df, as_of_date
    )

    if available.empty:
        return None

    available = available.dropna(
        subset=["start"]
    ).copy()

    available["duration"] = (
        available["end"] - available["start"]
    ).dt.days

    # Retain the latest historically available
    # version of each accounting period.

    available = (
        available.sort_values("filed")
        .drop_duplicates(
            subset=["start", "end"],
            keep="last"
        )
    )

    annual = available[
        available["duration"].between(350, 380)
    ]

    if annual.empty:
        return None

    latest_annual = annual.sort_values(
        ["end", "filed"]
    ).iloc[-1]

    interim = available[
        (available["end"] > latest_annual["end"])
        & (available["duration"].between(75, 290))
        & (
            available["start"]
            == latest_annual["end"]
            + pd.Timedelta(days=1)
        )
    ]

    if interim.empty:

        return {
            "TTM_Net_Income": float(
                latest_annual["val"]
            ),
            "Income_Period_End": latest_annual["end"],
            "Income_Filing_Date": latest_annual["filed"],
            "Income_Method": "Annual_Reported",
        }

    current_ytd = interim.sort_values(
        ["end", "filed"]
    ).iloc[-1]

    prior_ytd = available[
        (available["start"] == latest_annual["start"])
        & (
            (
                available["duration"]
                - current_ytd["duration"]
            ).abs() <= 8
        )
        & (
            available["end"]
            < latest_annual["end"]
        )
    ]

    if prior_ytd.empty:
        return None

    prior_ytd = prior_ytd.copy()

    prior_ytd["Duration_Difference"] = (
        prior_ytd["duration"]
        - current_ytd["duration"]
    ).abs()

    previous_ytd = prior_ytd.sort_values(
        ["Duration_Difference", "filed"],
        ascending=[True, False]
    ).iloc[0]

    ttm_income = (
        latest_annual["val"]
        + current_ytd["val"]
        - previous_ytd["val"]
    )

    latest_filing_date = max(
        latest_annual["filed"],
        current_ytd["filed"],
        previous_ytd["filed"]
    )

    return {
        "TTM_Net_Income": float(ttm_income),
        "Income_Period_End": current_ytd["end"],
        "Income_Filing_Date": latest_filing_date,
        "Income_Method": "Annual_Plus_YTD_Minus_Prior_YTD",
    }


def trailing_net_income(income_df, as_of_date):

    details = trailing_income_details(
        income_df, as_of_date
    )

    if details is None:
        return np.nan

    return details["TTM_Net_Income"]


def build_financial_snapshot(ticker, as_of_date):

    as_of_date = pd.Timestamp(as_of_date)

    facts = fetch_company_facts(ticker)

    equity_record = resolve_parent_equity(
        facts, as_of_date
    )

    if equity_record is None:
        return None

    income_df = extract_financial_metric(
        facts,
        "NetIncomeLoss"
    )

    income = trailing_income_details(
        income_df, as_of_date
    )

    if income is None:
        return None

    # Reject stale earnings information.

    income_age = (
        as_of_date - income["Income_Period_End"]
    ).days

    if income_age > 180:
        return None

    # Require matching equity and earnings periods.

    if equity_record["end"] != income["Income_Period_End"]:
        return None

    book_equity = float(equity_record["val"])

    net_income = income["TTM_Net_Income"]

    roe = (
        net_income / book_equity
        if book_equity > 0
        else np.nan
    )

    snapshot = {
        "Ticker": ticker,
        "Observation_Date": as_of_date,

        "Book_Equity": book_equity,
        "TTM_Net_Income": net_income,
        "ROE": roe,

        "Equity_Period_End": equity_record["end"],
        "Equity_Filing_Date": equity_record["filed"],
        "Equity_Method": equity_record["method"],

        "Income_Period_End": income["Income_Period_End"],
        "Income_Filing_Date": income["Income_Filing_Date"],
        "Income_Method": income["Income_Method"],
    }

    assert (
        snapshot["Equity_Filing_Date"]
        < as_of_date
    )

    assert (
        snapshot["Income_Filing_Date"]
        < as_of_date
    )

    return snapshot


if __name__ == "__main__":

    tickers = [
        "AAPL",
        "PG",
        "JNJ",
        "HD",
    ]

    dates = [
        "2016-01-01",
        "2018-01-01",
        "2020-01-01",
        "2022-01-01",
        "2024-01-01",
        "2025-01-01",
    ]

    snapshots = []

    for ticker in tickers:

        for date in dates:

            snapshot = build_financial_snapshot(
                ticker, date
            )

            if snapshot is not None:
                snapshots.append(snapshot)

    df = pd.DataFrame(snapshots)

    if df.empty:
        raise RuntimeError(
            "No financial snapshots generated."
        )

    print("\nHISTORICAL FINANCIAL SNAPSHOTS\n")
    print(df.to_string(index=False))

    print("\nCOVERAGE BY COMPANY")
    print(df.groupby("Ticker").size())

    print("\nMISSING VALUES")
    print(df.isna().sum())

    assert (
        df["Equity_Filing_Date"]
        < df["Observation_Date"]
    ).all()

    assert (
        df["Income_Filing_Date"]
        < df["Observation_Date"]
    ).all()

    assert (
        df["Equity_Period_End"]
        == df["Income_Period_End"]
    ).all()

    print("\nEquity filing-date validation passed.")
    print("Income filing-date validation passed.")
    print("Accounting period alignment passed.")