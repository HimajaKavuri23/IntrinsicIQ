"""
IntrinsicIQ - Expanded Multi-Company Research Dataset

Constructs and validates point-in-time financial
and market features across the expanded company universe.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.market_history import fetch_market_history

from src.data.company_universe import get_company_universe

from src.intelligence.feature_engineering import (
    build_company_dataset,
    ALL_FEATURES,
    TARGET,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

START_DATE = "2016-01-01"
END_DATE = "2025-11-01"

MARKET_START = "2015-01-01"
MARKET_END = "2026-01-01"

EXPECTED_MONTHS = len(
    pd.date_range(
        START_DATE,
        END_DATE,
        freq="MS"
    )
)

QUARANTINED_TICKERS = {"XOM"}

DATASET_FILE = "expanded_research_dataset.csv"
COVERAGE_FILE = "expanded_data_coverage.csv"


# ============================================================
# 2. COMPANY UNIVERSE
# ============================================================

def load_eligible_universe():

    universe = get_company_universe().copy()

    panel = pd.read_csv(
        OUTPUT_DIR / "v2_financial_panel.csv"
    )

    financial_counts = (
        panel.groupby("Ticker").size()
    )

    universe["Financial_Observations"] = (
        universe["Ticker"]
        .map(financial_counts)
        .fillna(0)
        .astype(int)
    )

    universe["Eligible"] = (
        (universe["Financial_Observations"] > 0)
        & (
            ~universe["Ticker"].isin(
                QUARANTINED_TICKERS
            )
        )
    )

    print("\nEXPANDED COMPANY UNIVERSE")

    print("Total companies:", len(universe))

    print(
        "Eligible companies:",
        universe["Eligible"].sum()
    )

    print(
        "Sectors:",
        universe["Sector"].nunique()
    )

    return universe


# ============================================================
# 3. BUILD EXPANDED RESEARCH DATASET
# ============================================================

def build_research_dataset():

    universe = load_eligible_universe()

    datasets = []
    coverage = []

    for index, row in universe.iterrows():

        ticker = row["Ticker"]
        sector = row["Sector"]

        print(
            f"\n[{index + 1}/{len(universe)}] "
            f"Processing {ticker}..."
        )

        coverage_record = {
            "Ticker": ticker,
            "Sector": sector,
            "Financial_Observations":
                row["Financial_Observations"],
            "Expected": EXPECTED_MONTHS,
            "Observations": 0,
            "Coverage_Pct": 0.0,
        }

        if not row["Eligible"]:

            coverage_record["Status"] = (
                "Identity_Review"
                if ticker in QUARANTINED_TICKERS
                else "No_Financial_Data"
            )

            coverage.append(coverage_record)

            continue

        try:

            market_data = fetch_market_history(
                ticker,
                start=MARKET_START,
                end=MARKET_END
            )

            if market_data is None or market_data.empty:

                coverage_record["Status"] = (
                    "No_Market_Data"
                )

                coverage.append(coverage_record)

                continue

            df = build_company_dataset(
                ticker,
                market_data,
                start=START_DATE,
                end=END_DATE
            )

            if df.empty:

                coverage_record["Status"] = (
                    "No_Eligible_Features"
                )

                coverage.append(coverage_record)

                continue

            df["Sector"] = sector

            datasets.append(df)

            coverage_record.update({
                "Observations": len(df),

                "Coverage_Pct":
                    100 * len(df) / EXPECTED_MONTHS,

                "Status": "Success",
            })

            coverage.append(coverage_record)

            print(
                f"Generated {len(df)} observations."
            )

        except Exception as error:

            coverage_record["Status"] = (
                f"Error: {error}"
            )

            coverage.append(coverage_record)

            print(f"Error processing {ticker}: {error}")

    if not datasets:

        raise RuntimeError(
            "No research datasets generated."
        )

    dataset = pd.concat(
        datasets,
        ignore_index=True
    )

    dataset = dataset.sort_values(
        ["Observation_Date", "Ticker"]
    ).reset_index(drop=True)

    return dataset, pd.DataFrame(coverage)


# ============================================================
# 4. DATASET VALIDATION
# ============================================================

def validate_dataset(dataset):

    required_columns = ALL_FEATURES + [TARGET]

    assert not dataset.duplicated(
        ["Ticker", "Observation_Date"]
    ).any(), "Duplicate observations detected."

    date_columns = [
        "Observation_Date",
        "Equity_Filing_Date",
        "Income_Filing_Date",
        "Shares_Filing_Date",
        "Price_Date",
        "Equity_Period_End",
        "Income_Period_End",
        "Entry_Date",
        "Exit_Date",
    ]

    for column in date_columns:

        dataset[column] = pd.to_datetime(
            dataset[column],
            errors="raise"
        )

        assert dataset[column].notna().all(), (
            f"Missing date: {column}"
        )

    # Historical information availability.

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

    # Accounting period alignment.

    assert (
        dataset["Equity_Period_End"]
        == dataset["Income_Period_End"]
    ).all(), "Accounting period mismatch."

    # Financial statement freshness.

    statement_age = (
        dataset["Observation_Date"]
        - dataset["Equity_Period_End"]
    ).dt.days

    assert statement_age.between(
        0, 180
    ).all(), "Stale financial statements detected."

    dataset["Statement_Age_Days"] = statement_age

    # Forward-return validation.

    assert (
        dataset["Entry_Date"]
        >= dataset["Observation_Date"]
    ).all()

    assert (
        dataset["Exit_Date"]
        > dataset["Entry_Date"]
    ).all()

    # Financial eligibility.

    finite_features = np.isfinite(
        dataset[required_columns]
        .to_numpy(dtype=float)
    ).all(axis=1)

    valid_financials = (
        (dataset["Market_Cap"] > 0)
        & (dataset["Book_Equity"] > 0)
        & np.isfinite(dataset["Market_Cap"])
        & np.isfinite(dataset["Book_Equity"])
        & np.isfinite(dataset["TTM_Net_Income"])
    )

    valid_rows = (
        finite_features
        & valid_financials
    )

    clean_dataset = dataset.loc[
        valid_rows
    ].copy()

    print(
        "\nInvalid observations removed:",
        len(dataset) - len(clean_dataset)
    )

    if clean_dataset.empty:

        raise RuntimeError(
            "No valid observations remain."
        )

    assert np.isfinite(
        clean_dataset[required_columns]
        .to_numpy(dtype=float)
    ).all()

    return clean_dataset.reset_index(drop=True)


# ============================================================
# 5. COVERAGE REPORTING
# ============================================================

def update_coverage(dataset, coverage):

    coverage = coverage.copy()

    final_counts = (
        dataset.groupby("Ticker").size()
    )

    coverage["Validated_Observations"] = (
        coverage["Ticker"]
        .map(final_counts)
        .fillna(0)
        .astype(int)
    )

    coverage["Validated_Coverage_Pct"] = (
        100
        * coverage["Validated_Observations"]
        / EXPECTED_MONTHS
    )

    removed_all = (
        (coverage["Status"] == "Success")
        & (coverage["Validated_Observations"] == 0)
    )

    coverage.loc[
        removed_all,
        "Status"
    ] = "No_Validated_Observations"

    return coverage


# ============================================================
# 6. EXECUTE DATASET CONSTRUCTION
# ============================================================

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset, coverage = build_research_dataset()

    print("\nRAW DATASET DIMENSIONS")
    print(dataset.shape)

    dataset = validate_dataset(dataset)

    coverage = update_coverage(
        dataset,
        coverage
    )

    print("\nEXPANDED RESEARCH DATASET SUMMARY")

    print("Observations:", len(dataset))

    print(
        "Companies:",
        dataset["Ticker"].nunique()
    )

    print(
        "Sectors:",
        dataset["Sector"].nunique()
    )

    print("\nObservation period:")

    print(dataset["Observation_Date"].min())
    print(dataset["Observation_Date"].max())

    print("\nFINAL VALIDATED COVERAGE")

    print(
        coverage.round(2)
        .to_string(index=False)
    )

    print("\nCOVERAGE BY SECTOR")

    print(
        dataset.groupby("Sector")
        .agg(
            Companies=("Ticker", "nunique"),
            Observations=("Ticker", "size")
        )
        .to_string()
    )

    print("\nCOVERAGE BY YEAR")

    print(
        dataset.assign(
            Year=dataset["Observation_Date"].dt.year
        )
        .groupby("Year")
        .agg(
            Companies=("Ticker", "nunique"),
            Observations=("Ticker", "size")
        )
        .to_string()
    )

    print("\nMISSING VALUES")
    print(dataset.isna().sum())

    print("\nEQUITY ACCOUNTING METHODS")

    print(
        dataset["Equity_Method"].value_counts()
    )

    print("\nINCOME RECONSTRUCTION METHODS")

    print(
        dataset["Income_Method"].value_counts()
    )

    print("\nFEATURE SUMMARY")

    print(
        dataset[ALL_FEATURES + [TARGET]]
        .describe()
        .round(4)
        .to_string()
    )

    dataset.to_csv(
        OUTPUT_DIR / DATASET_FILE,
        index=False
    )

    coverage.to_csv(
        OUTPUT_DIR / COVERAGE_FILE,
        index=False
    )

    print("\nAll dataset validation checks passed.")

    print("\nFiles saved:")

    print(OUTPUT_DIR / DATASET_FILE)
    print(OUTPUT_DIR / COVERAGE_FILE)

    print("\nExpanded dataset construction completed.")