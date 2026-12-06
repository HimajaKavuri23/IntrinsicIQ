"""
IntrinsicIQ - Multi-Company Research Dataset
ISE 537 Final Project

Builds and validates a historically aligned financial
and market dataset with accounting provenance.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.market_history import fetch_market_history

from src.intelligence.feature_engineering import (
    build_company_dataset,
    ALL_FEATURES,
    TARGET,
)


TICKERS = [
    "AAPL",
    "MSFT",
    "AMZN",
    "JPM",
    "WMT",
    "PG",
    "KO",
    "JNJ",
    "XOM",
    "CVX",
    "HD",
]

START_DATE = "2016-01-01"
END_DATE = "2025-11-01"

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

EXPECTED_MONTHS = len(
    pd.date_range(
        START_DATE,
        END_DATE,
        freq="MS"
    )
)


def build_research_dataset():

    datasets = []
    coverage = []

    for ticker in TICKERS:

        print(f"\nProcessing {ticker}...")

        try:

            market_data = fetch_market_history(
                ticker,
                start="2015-01-01",
                end="2026-12-06"
            )

            df = build_company_dataset(
                ticker,
                market_data,
                start=START_DATE,
                end=END_DATE
            )

            if df.empty:

                coverage.append({
                    "Ticker": ticker,
                    "Observations": 0,
                    "Expected": EXPECTED_MONTHS,
                    "Coverage_Pct": 0.0,
                    "Status": "No observations"
                })

                continue

            datasets.append(df)

            coverage.append({
                "Ticker": ticker,
                "Observations": len(df),
                "Expected": EXPECTED_MONTHS,
                "Coverage_Pct": (
                    100 * len(df) / EXPECTED_MONTHS
                ),
                "Status": "Success"
            })

            print(f"Generated {len(df)} observations.")

        except Exception as error:

            print(f"Error processing {ticker}: {error}")

            coverage.append({
                "Ticker": ticker,
                "Observations": 0,
                "Expected": EXPECTED_MONTHS,
                "Coverage_Pct": 0.0,
                "Status": str(error)
            })

    if not datasets:
        raise RuntimeError("No datasets generated.")

    dataset = pd.concat(
        datasets,
        ignore_index=True
    )

    dataset = dataset.sort_values(
        ["Observation_Date", "Ticker"]
    ).reset_index(drop=True)

    coverage_df = pd.DataFrame(coverage)

    return dataset, coverage_df


def validate_dataset(dataset):

    required_columns = ALL_FEATURES + [TARGET]

    assert not dataset.duplicated(
        ["Ticker", "Observation_Date"]
    ).any(), "Duplicate observations detected."

    # Validate historical information availability.

    for column in [
        "Equity_Filing_Date",
        "Income_Filing_Date",
        "Shares_Filing_Date",
        "Price_Date",
    ]:

        assert (
            dataset[column]
            < dataset["Observation_Date"]
        ).all(), f"Historical date violation: {column}"

    # Validate accounting period alignment.

    assert (
        dataset["Equity_Period_End"]
        == dataset["Income_Period_End"]
    ).all(), "Accounting period mismatch."

    # Validate financial statement freshness.

    statement_age = (
        dataset["Observation_Date"]
        - dataset["Equity_Period_End"]
    ).dt.days

    assert statement_age.between(
        0, 180
    ).all(), "Stale financial statements detected."

    # Validate forward-return construction.

    assert (
        dataset["Entry_Date"]
        >= dataset["Observation_Date"]
    ).all()

    assert (
        dataset["Exit_Date"]
        > dataset["Entry_Date"]
    ).all()

    # Validate financial inputs.

    assert (
        dataset["Book_Equity"] > 0
    ).all()

    assert (
        dataset["Market_Cap"] > 0
    ).all()

    valid_rows = np.isfinite(
        dataset[required_columns]
    ).all(axis=1)

    clean_dataset = dataset.loc[
        valid_rows
    ].copy()

    print(
        "\nInvalid observations removed:",
        len(dataset) - len(clean_dataset)
    )

    if clean_dataset.empty:
        raise RuntimeError("No valid observations remain.")

    return clean_dataset.reset_index(drop=True)


if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset, coverage = build_research_dataset()

    print("\nRAW DATA COVERAGE")
    print(coverage.to_string(index=False))

    print("\nRaw dataset dimensions:")
    print(dataset.shape)

    dataset = validate_dataset(dataset)

    print("\nFinal dataset dimensions:")
    print(dataset.shape)

    print("\nObservations by company:")
    print(dataset.groupby("Ticker").size())

    print("\nObservation period:")
    print(dataset["Observation_Date"].min())
    print(dataset["Observation_Date"].max())

    print("\nMissing values:")
    print(dataset.isna().sum())

    print("\nEquity calculation methods:")
    print(dataset["Equity_Method"].value_counts())

    print("\nIncome calculation methods:")
    print(dataset["Income_Method"].value_counts())

    print("\nFeature summary:")
    print(
        dataset[ALL_FEATURES + [TARGET]]
        .describe()
        .round(4)
        .to_string()
    )

    # Update coverage using validated observations.

    final_counts = dataset.groupby("Ticker").size()

    coverage["Validated_Observations"] = (
        coverage["Ticker"]
        .map(final_counts)
        .fillna(0)
        .astype(int)
    )

    coverage["Validated_Coverage_Pct"] = (
        100 * coverage["Validated_Observations"]
        / EXPECTED_MONTHS
    )

    dataset.to_csv(
        OUTPUT_DIR / "research_dataset.csv",
        index=False
    )

    coverage.to_csv(
        OUTPUT_DIR / "data_coverage.csv",
        index=False
    )

    print("\nFINAL VALIDATED COVERAGE")
    print(coverage.to_string(index=False))

    print("\nAll dataset validation checks passed.")

    print("\nFiles saved:")
    print(OUTPUT_DIR / "research_dataset.csv")
    print(OUTPUT_DIR / "data_coverage.csv")