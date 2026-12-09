"""
IntrinsicIQ - Research Data Quality Diagnostics
ISE 537 Final Project
"""

import pandas as pd

from src.data.historical_fundamentals import (
    fetch_company_facts,
    extract_financial_metric,
)

from src.data.point_in_time import build_financial_snapshot

from src.data.market_cap import historical_shares_outstanding


def diagnose_company(ticker):

    facts = fetch_company_facts(ticker)

    equity = extract_financial_metric(
        facts, "StockholdersEquity"
    )

    income = extract_financial_metric(
        facts, "NetIncomeLoss"
    )

    shares = extract_financial_metric(
        facts,
        "EntityCommonStockSharesOutstanding",
        unit="shares",
        taxonomy="dei"
    )

    print(f"\n{'=' * 60}")
    print(f"COMPANY: {ticker}")
    print(f"{'=' * 60}")

    print("Equity records:", len(equity))
    print("Net income records:", len(income))
    print("Shares records:", len(shares))

    tags = facts.get("facts", {}).get("us-gaap", {})

    print("\nAvailable alternative accounting tags:")

    for tag in [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        "NetIncomeLoss",
        "ProfitLoss",
        "NetIncomeLossAvailableToCommonStockholdersBasic",
        "CommonStockSharesOutstanding",
    ]:
        print(f"{tag}: {tag in tags}")

    dates = [
        "2016-01-01",
        "2018-01-01",
        "2020-01-01",
        "2022-01-01",
        "2024-01-01",
        "2025-01-01",
    ]

    for date in dates:

        snapshot = build_financial_snapshot(
            ticker, date
        )

        share_data = historical_shares_outstanding(
            ticker, date
        )

        print(f"\nDate: {date}")

        if snapshot is None:
            print("Financial snapshot unavailable")
        else:
            print("Book equity:", snapshot["Book_Equity"])
            print("TTM income:", snapshot["TTM_Net_Income"])
            print("ROE:", snapshot["ROE"])

        if share_data is None:
            print("Shares outstanding unavailable")
        else:
            print(
                "Shares outstanding:",
                share_data["Shares_Outstanding"]
            )


if __name__ == "__main__":

    dataset = pd.read_csv(
        "results/research_dataset.csv"
    )

    print("\nEXTREME ROE OBSERVATIONS\n")

    columns = [
        "Ticker",
        "Observation_Date",
        "ROE",
        "Earnings_Yield",
        "Book_to_Market",
        "Market_Cap",
        "Valuation_Gap",
    ]

    print(
        dataset.nlargest(10, "ROE")[columns]
        .to_string(index=False)
    )

    print("\nCOMPANY COVERAGE PERIODS\n")

    print(
        dataset.groupby("Ticker")
        .agg(
            Observations=("Observation_Date", "count"),
            First_Date=("Observation_Date", "min"),
            Last_Date=("Observation_Date", "max"),
        )
        .to_string()
    )

    for ticker in ["PG", "JNJ", "HD"]:
        diagnose_company(ticker)