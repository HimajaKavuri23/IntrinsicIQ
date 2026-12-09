"""
IntrinsicIQ V2 - Historical Financial Panel

Constructs a multi-sector, point-in-time financial
dataset for earnings forecasting and model evaluation.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.company_universe import get_company_universe
from src.data.point_in_time import build_financial_snapshot


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

START_DATE = "2011-01-01"
END_DATE = "2025-10-01"

# Temporarily quarantine unresolved company identities.
QUARANTINED_TICKERS = {"XOM"}


def build_company_panel(ticker, sector):

    dates = pd.date_range(
        start=START_DATE,
        end=END_DATE,
        freq="QS"
    )

    records = []

    for date in dates:

        snapshot = build_financial_snapshot(
            ticker,
            date
        )

        if snapshot is None:
            continue

        snapshot["Sector"] = sector

        records.append(snapshot)

    if not records:
        return pd.DataFrame()

    return pd.DataFrame(records)


def build_financial_panel():

    universe = get_company_universe()

    datasets = []
    coverage = []

    expected = len(pd.date_range(
        START_DATE,
        END_DATE,
        freq="QS"
    ))

    for index, row in universe.iterrows():

        ticker = row["Ticker"]
        sector = row["Sector"]

        print(
            f"[{index + 1}/{len(universe)}] "
            f"Processing {ticker}..."
        )

        if ticker in QUARANTINED_TICKERS:

            coverage.append({
                "Ticker": ticker,
                "Sector": sector,
                "Observations": 0,
                "Expected": expected,
                "Status": "Identity_Review"
            })

            continue

        try:

            company = build_company_panel(
                ticker,
                sector
            )

            if not company.empty:
                datasets.append(company)

            coverage.append({
                "Ticker": ticker,
                "Sector": sector,
                "Observations": len(company),
                "Expected": expected,
                "Status": (
                    "Success"
                    if not company.empty
                    else "No_Data"
                )
            })

            print(
                "  Financial observations:",
                len(company)
            )

        except Exception as error:

            coverage.append({
                "Ticker": ticker,
                "Sector": sector,
                "Observations": 0,
                "Expected": expected,
                "Status": str(error)
            })

            print("  Error:", error)

    if not datasets:
        raise RuntimeError(
            "No financial observations generated."
        )

    panel = pd.concat(
        datasets,
        ignore_index=True
    )

    panel = panel.sort_values(
        ["Ticker", "Observation_Date"]
    ).reset_index(drop=True)

    coverage = pd.DataFrame(coverage)

    coverage["Coverage_Pct"] = (
        100 * coverage["Observations"]
        / coverage["Expected"]
    )

    return panel, coverage


def validate_panel(panel):

    assert not panel.duplicated(
        ["Ticker", "Observation_Date"]
    ).any()

    assert (
        panel["Income_Filing_Date"]
        < panel["Observation_Date"]
    ).all()

    assert (
        panel["Equity_Filing_Date"]
        < panel["Observation_Date"]
    ).all()

    assert (
        panel["Income_Period_End"]
        == panel["Equity_Period_End"]
    ).all()

    assert np.isfinite(
        panel["TTM_Net_Income"]
    ).all()

    assert np.isfinite(
        panel["Book_Equity"]
    ).all()

    print("\nFinancial panel validation passed.")



def enrich_financial_drivers(panel):

    from src.data.historical_fundamentals import (
        fetch_company_facts,
        extract_financial_metric,
        available_as_of,
    )

    from src.data.point_in_time import trailing_income_details

    revenue_tags = [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ]

    datasets = []

    for ticker, company in panel.groupby("Ticker"):

        print(f"Enriching financial drivers: {ticker}")

        company = company.copy()

        company["TTM_Revenue"] = np.nan
        company["Total_Assets"] = np.nan
        company["Revenue_Filing_Date"] = pd.NaT
        company["Assets_Filing_Date"] = pd.NaT
        company["Revenue_Tag"] = None

        facts = fetch_company_facts(ticker)

        revenues = {
            tag: extract_financial_metric(facts, tag)
            for tag in revenue_tags
        }

        assets = extract_financial_metric(
            facts, "Assets"
        )

        for index, row in company.iterrows():

            date = pd.Timestamp(row["Observation_Date"])
            period = pd.Timestamp(row["Income_Period_End"])

            # Revenue-based forecasting is not applied
            # to financial institutions.

            if row["Sector"] != "Financials":

                for tag, revenue in revenues.items():

                    if revenue.empty:
                        continue

                    result = trailing_income_details(
                        revenue,
                        date,
                        period_end=period
                    )

                    if result is None:
                        continue

                    value = result["TTM_Net_Income"]

                    if not np.isfinite(value) or value <= 0:
                        continue

                    company.loc[index, "TTM_Revenue"] = value

                    company.loc[index, "Revenue_Filing_Date"] = (
                        result["Income_Filing_Date"]
                    )

                    company.loc[index, "Revenue_Tag"] = tag

                    break

            available_assets = available_as_of(
                assets, date
            )

            if not available_assets.empty:

                matched = available_assets[
                    available_assets["end"] == period
                ]

                if not matched.empty:

                    selected = matched.sort_values(
                        "filed"
                    ).iloc[-1]

                    if selected["val"] > 0:

                        company.loc[index, "Total_Assets"] = (
                            float(selected["val"])
                        )

                        company.loc[index, "Assets_Filing_Date"] = (
                            selected["filed"]
                        )

        datasets.append(company)

    enriched = pd.concat(
        datasets, ignore_index=True
    )

    enriched["Net_Profit_Margin"] = (
        enriched["TTM_Net_Income"]
        / enriched["TTM_Revenue"]
    )

    enriched["ROA"] = (
        enriched["TTM_Net_Income"]
        / enriched["Total_Assets"]
    )

    for column in [
        "Revenue_Filing_Date",
        "Assets_Filing_Date"
    ]:

        valid = enriched[column].notna()

        assert (
            enriched.loc[valid, column]
            < enriched.loc[valid, "Observation_Date"]
        ).all(), f"Date violation: {column}"

    assert not enriched.duplicated([
        "Ticker", "Observation_Date"
    ]).any()

    return enriched.sort_values([
        "Ticker", "Observation_Date"
    ]).reset_index(drop=True)


if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    panel, coverage = build_financial_panel()

    validate_panel(panel)

    print("\nFINANCIAL PANEL SUMMARY")

    print("Observations:", len(panel))
    print("Companies:", panel["Ticker"].nunique())
    print("Sectors:", panel["Sector"].nunique())

    print("\nDate range:")
    print(panel["Observation_Date"].min())
    print(panel["Observation_Date"].max())

    print("\nCOVERAGE BY COMPANY")
    print(coverage.round(2).to_string(index=False))

    print("\nCOVERAGE BY SECTOR")

    print(
        panel.groupby("Sector")
        .agg(
            Companies=("Ticker", "nunique"),
            Observations=("Ticker", "size")
        )
        .to_string()
    )

    print("\nFINANCIAL CHARACTERISTICS")

    print(
        "Negative earnings observations:",
        (panel["TTM_Net_Income"] < 0).sum()
    )

    print(
        "Nonpositive equity observations:",
        (panel["Book_Equity"] <= 0).sum()
    )

    print("\nMISSING VALUES")
    print(panel.isna().sum())

    panel.to_csv(
        OUTPUT_DIR / "v2_financial_panel.csv",
        index=False
    )

    coverage.to_csv(
        OUTPUT_DIR / "v2_financial_panel_coverage.csv",
        index=False
    )

    print("\nFinancial panel construction completed.")