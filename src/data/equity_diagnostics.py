"""
IntrinsicIQ - Equity Accounting Tag Diagnostics
ISE 537 Final Project
"""

from src.data.historical_fundamentals import (
    fetch_company_facts,
    extract_financial_metric,
    available_as_of,
)


EQUITY_TAGS = [
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    "MinorityInterest",
    "NoncontrollingInterestInConsolidatedEntity",
    "TemporaryEquityCarryingAmountAttributableToParent",
    "TemporaryEquityCarryingAmountAttributableToNoncontrollingInterests",
]


DATES = [
    "2016-01-01",
    "2018-01-01",
    "2020-01-01",
    "2022-01-01",
    "2024-01-01",
    "2025-01-01",
]


def diagnose_equity_tags(ticker):

    facts = fetch_company_facts(ticker)

    print("\n" + "=" * 70)
    print("COMPANY:", ticker)
    print("=" * 70)

    for tag in EQUITY_TAGS:

        df = extract_financial_metric(facts, tag)

        print("\nACCOUNTING TAG:", tag)
        print("Records:", len(df))

        if df.empty:
            continue

        print("Earliest period:", df["end"].min())
        print("Latest period:", df["end"].max())

        for date in DATES:

            available = available_as_of(df, date)

            if available.empty:
                print(date, "| No available data")
                continue

            latest = available.sort_values(
                ["end", "filed"]
            ).iloc[-1]

            print(
                date,
                "| Value:", f'{latest["val"]:,.0f}',
                "| Period:", latest["end"].date(),
                "| Filed:", latest["filed"].date()
            )


if __name__ == "__main__":

    for ticker in ["PG", "JNJ"]:
        diagnose_equity_tags(ticker)