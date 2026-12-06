"""
IntrinsicIQ - Historical Equity Accounting Resolver
ISE 537 Final Project

Resolves accounting tag differences while preserving
historical filing dates and reporting-period consistency.
"""

import pandas as pd

from src.data.historical_fundamentals import (
    fetch_company_facts,
    extract_financial_metric,
    available_as_of,
)


def resolve_parent_equity(facts, as_of_date):

    direct = available_as_of(
        extract_financial_metric(
            facts,
            "StockholdersEquity"
        ),
        as_of_date
    )

    total = available_as_of(
        extract_financial_metric(
            facts,
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
        ),
        as_of_date
    )

    minority = available_as_of(
        extract_financial_metric(
            facts,
            "MinorityInterest"
        ),
        as_of_date
    )

    candidates = []

    # Method 1: Direct parent-company equity.
    if not direct.empty:

        latest = direct.sort_values(
            ["end", "filed"]
        ).iloc[-1]

        candidates.append({
            "val": float(latest["val"]),
            "end": latest["end"],
            "filed": latest["filed"],
            "method": "Direct_Parent_Equity"
        })

    # Method 2: Total equity minus minority interest.
    # Require matching reporting periods and filings.
    if not total.empty and not minority.empty:

        matched = total.merge(
            minority,
            on=["end", "filed", "accn"],
            suffixes=("_total", "_minority")
        )

        if not matched.empty:

            latest = matched.sort_values(
                ["end", "filed"]
            ).iloc[-1]

            candidates.append({
                "val": float(
                    latest["val_total"]
                    - latest["val_minority"]
                ),
                "end": latest["end"],
                "filed": latest["filed"],
                "method": "Total_Equity_Minus_NCI"
            })

    if not candidates:
        return None

    # Select the most recent reporting period.
    # Prefer direct parent equity when dates are equal.
    candidates.sort(
        key=lambda x: (
            x["end"],
            x["filed"],
            x["method"] == "Direct_Parent_Equity"
        )
    )

    selected = candidates[-1]

    # Reject stale financial statements.
    age = (
        pd.Timestamp(as_of_date)
        - selected["end"]
    ).days

    if age > 180:
        return None

    return selected


if __name__ == "__main__":

    dates = [
        "2016-01-01",
        "2018-01-01",
        "2020-01-01",
        "2022-01-01",
        "2024-01-01",
        "2025-01-01",
    ]

    rows = []

    for ticker in ["AAPL", "PG", "JNJ", "HD"]:

        facts = fetch_company_facts(ticker)

        for date in dates:

            equity = resolve_parent_equity(
                facts,
                date
            )

            if equity is None:

                rows.append({
                    "Ticker": ticker,
                    "Observation_Date": date,
                    "Status": "Unavailable"
                })

                continue

            rows.append({
                "Ticker": ticker,
                "Observation_Date": date,
                "Book_Equity": equity["val"],
                "Period_End": equity["end"],
                "Filing_Date": equity["filed"],
                "Method": equity["method"],
                "Status": "Available"
            })

    df = pd.DataFrame(rows)

    print("\nHISTORICAL EQUITY RESOLUTION\n")
    print(df.to_string(index=False))

    print("\nCoverage by company:")

    print(
        df.groupby(["Ticker", "Status"])
        .size()
    )