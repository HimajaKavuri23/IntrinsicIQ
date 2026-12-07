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