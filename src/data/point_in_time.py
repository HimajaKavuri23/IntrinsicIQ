"""
IntrinsicIQ - Point-in-Time Financial Data Engine

Constructs historically aligned financial snapshots
using parent-company earnings reconciliation and
multiple trailing-income reconstruction methods.
"""

import numpy as np
import pandas as pd

from src.data.historical_fundamentals import (
    fetch_company_facts,
    extract_financial_metric,
    available_as_of,
)

from src.data.equity_resolver import (
    resolve_equity_candidates,
)


MAX_STATEMENT_AGE = 180


# ============================================================
# 1. HISTORICAL BALANCE SHEET
# ============================================================

def latest_balance_sheet(metric_df, as_of_date):

    available = available_as_of(
        metric_df,
        as_of_date
    )

    if available.empty:
        return None

    return available.sort_values(
        ["end", "filed"]
    ).iloc[-1]


# ============================================================
# 2. PARENT-COMPANY EARNINGS RECONCILIATION
# ============================================================

def resolve_income_records(facts, as_of_date):

    direct = available_as_of(
        extract_financial_metric(
            facts,
            "NetIncomeLoss"
        ),
        as_of_date
    )

    consolidated = available_as_of(
        extract_financial_metric(
            facts,
            "ProfitLoss"
        ),
        as_of_date
    )

    minority = available_as_of(
        extract_financial_metric(
            facts,
            "NetIncomeLossAttributableToNoncontrollingInterest"
        ),
        as_of_date
    )

    datasets = []

    if not direct.empty:

        direct = direct.dropna(
            subset=["start"]
        ).copy()

        direct["Accounting_Method"] = (
            "Direct_Parent_Income"
        )

        direct["Priority"] = 1

        datasets.append(direct)

    if not consolidated.empty and not minority.empty:

        consolidated = consolidated.dropna(
            subset=["start"]
        )

        minority = minority.dropna(
            subset=["start"]
        )

        matched = consolidated.merge(
            minority,
            on=["start", "end", "filed", "accn"],
            suffixes=("_total", "_minority")
        )

        if not matched.empty:

            reconstructed = matched[[
                "start",
                "end",
                "filed",
                "accn",
            ]].copy()

            reconstructed["val"] = (
                matched["val_total"]
                - matched["val_minority"]
            )

            reconstructed["Accounting_Method"] = (
                "Consolidated_Income_Minus_NCI"
            )

            reconstructed["Priority"] = 2

            datasets.append(reconstructed)

    if not datasets:
        return pd.DataFrame()

    income = pd.concat(
        datasets,
        ignore_index=True
    )

    income = income[
        np.isfinite(income["val"])
    ].copy()

    income = (
        income.sort_values(
            ["filed", "Priority"],
            ascending=[False, True]
        )
        .drop_duplicates(
            ["start", "end"],
            keep="first"
        )
        .reset_index(drop=True)
    )

    return income


# ============================================================
# 3. TRAILING TWELVE-MONTH EARNINGS
# ============================================================

def trailing_income_details(
    income_df,
    as_of_date,
    period_end=None
):

    available = available_as_of(
        income_df,
        as_of_date
    )

    if available.empty:
        return None

    available = available.dropna(
        subset=["start"]
    ).copy()

    if period_end is not None:

        period_end = pd.Timestamp(period_end)

        available = available[
            available["end"] <= period_end
        ]

    if available.empty:
        return None

    available["duration"] = (
        available["end"]
        - available["start"]
    ).dt.days

    available = (
        available.sort_values("filed")
        .drop_duplicates(
            ["start", "end"],
            keep="last"
        )
    )

    if period_end is None:
        period_end = available["end"].max()

    def make_result(value, records, method):

        records = pd.DataFrame(records)

        sources = (
            records["Accounting_Method"]
            .unique()
            .tolist()
            if "Accounting_Method" in records.columns
            else ["Direct_Parent_Income"]
        )

        if not np.isfinite(value):
            return None

        return {
            "TTM_Net_Income": float(value),

            "Income_Period_End":
                period_end,

            "Income_Filing_Date":
                records["filed"].max(),

            "Income_Method":
                method,

            "Income_Accounting_Method":
                "+".join(sorted(sources)),
        }

    # --------------------------------------------------------
    # Method 1: Direct annual earnings
    # --------------------------------------------------------

    annual = available[
        available["duration"].between(350, 380)
    ]

    exact_annual = annual[
        annual["end"] == period_end
    ]

    if not exact_annual.empty:

        row = exact_annual.sort_values(
            "filed"
        ).iloc[-1]

        return make_result(
            row["val"],
            [row],
            "Annual_Reported"
        )

    # --------------------------------------------------------
    # Method 2: Annual + current YTD - prior YTD
    # --------------------------------------------------------

    previous_annual = annual[
        annual["end"] < period_end
    ]

    if not previous_annual.empty:

        annual_row = previous_annual.sort_values(
            ["end", "filed"]
        ).iloc[-1]

        current_ytd = available[
            (available["end"] == period_end)
            & available["duration"].between(75, 290)
            & (
                available["start"]
                == pd.Timestamp(annual_row["end"])
                + pd.Timedelta(days=1)
            )
        ]

        if not current_ytd.empty:

            current = current_ytd.sort_values(
                "filed"
            ).iloc[-1]

            previous_ytd = available[
                (
                    available["start"]
                    == annual_row["start"]
                )
                & (
                    (
                        available["duration"]
                        - current["duration"]
                    ).abs() <= 8
                )
                & (
                    available["end"]
                    < pd.Timestamp(annual_row["end"])
                )
            ].copy()

            if not previous_ytd.empty:

                previous_ytd["Duration_Difference"] = (
                    previous_ytd["duration"]
                    - current["duration"]
                ).abs()

                prior = previous_ytd.sort_values(
                    ["Duration_Difference", "filed"],
                    ascending=[True, False]
                ).iloc[0]

                income = (
                    annual_row["val"]
                    + current["val"]
                    - prior["val"]
                )

                return make_result(
                    income,
                    [annual_row, current, prior],
                    "Annual_Plus_YTD_Minus_Prior_YTD"
                )

    # --------------------------------------------------------
    # Method 3: Four consecutive reported quarters
    # --------------------------------------------------------

    quarters = available[
        available["duration"].between(75, 105)
    ].copy()

    chain = []

    required_end = period_end

    for _ in range(4):

        matches = quarters[
            quarters["end"] == required_end
        ]

        if matches.empty:
            break

        quarter = matches.sort_values(
            "filed"
        ).iloc[-1]

        chain.append(quarter)

        required_end = (
            pd.Timestamp(quarter["start"])
            - pd.Timedelta(days=1)
        )

    if len(chain) == 4:

        duration = (
            period_end - chain[-1]["start"]
        ).days

        if 350 <= duration <= 380:

            income = sum(
                row["val"]
                for row in chain
            )

            return make_result(
                income,
                chain,
                "Four_Consecutive_Quarters"
            )

    return None


def trailing_net_income(income_df, as_of_date):

    details = trailing_income_details(
        income_df,
        as_of_date
    )

    if details is None:
        return np.nan

    return details["TTM_Net_Income"]


# ============================================================
# 4. MATCHED FINANCIAL SNAPSHOT
# ============================================================

def build_financial_snapshot(
    ticker,
    as_of_date
):

    as_of_date = pd.Timestamp(as_of_date)

    facts = fetch_company_facts(ticker)

    equity_candidates = resolve_equity_candidates(
        facts,
        as_of_date
    )

    if equity_candidates.empty:
        return None

    income_records = resolve_income_records(
        facts,
        as_of_date
    )

    if income_records.empty:
        return None

    # Search from newest to oldest reporting period.
    # Retain the latest period with both valid equity
    # and valid trailing earnings.

    for _, equity in equity_candidates.iterrows():

        period_end = equity["end"]

        age = (
            as_of_date - period_end
        ).days

        if not 0 <= age <= MAX_STATEMENT_AGE:
            continue

        income = trailing_income_details(
            income_records,
            as_of_date,
            period_end=period_end
        )

        if income is None:
            continue

        if income["Income_Period_End"] != period_end:
            continue

        book_equity = float(equity["val"])

        net_income = float(
            income["TTM_Net_Income"]
        )

        if not np.isfinite(
            [book_equity, net_income]
        ).all():
            continue

        roe = (
            net_income / book_equity
            if book_equity > 0
            else np.nan
        )

        snapshot = {
            "Ticker": ticker,

            "Observation_Date":
                as_of_date,

            "Book_Equity":
                book_equity,

            "TTM_Net_Income":
                net_income,

            "ROE":
                roe,

            "Equity_Period_End":
                period_end,

            "Equity_Filing_Date":
                equity["filed"],

            "Equity_Method":
                equity["method"],

            "Income_Period_End":
                income["Income_Period_End"],

            "Income_Filing_Date":
                income["Income_Filing_Date"],

            "Income_Method":
                income["Income_Method"],

            "Income_Accounting_Method":
                income["Income_Accounting_Method"],

            "Statement_Age_Days":
                age,
        }

        assert (
            snapshot["Equity_Filing_Date"]
            < as_of_date
        )

        assert (
            snapshot["Income_Filing_Date"]
            < as_of_date
        )

        assert (
            snapshot["Equity_Period_End"]
            == snapshot["Income_Period_End"]
        )

        return snapshot

    return None


# ============================================================
# 5. MODULE VALIDATION
# ============================================================

if __name__ == "__main__":

    tickers = [
        "AAPL", "PG", "JNJ", "HD",
        "PNC", "SO", "FCX", "CAT",
        "AVGO", "TGT", "EOG", "AEP", "EXC",
    ]

    dates = [
        "2016-01-01",
        "2018-01-01",
        "2020-01-01",
        "2022-01-01",
        "2024-01-01",
        "2025-01-01",
    ]

    records = []

    for ticker in tickers:

        print(f"Processing {ticker}...")

        for date in dates:

            snapshot = build_financial_snapshot(
                ticker,
                date
            )

            if snapshot is not None:
                records.append(snapshot)

    if not records:
        raise RuntimeError(
            "No financial snapshots generated."
        )

    df = pd.DataFrame(records)

    print("\nFINANCIAL SNAPSHOT COVERAGE")

    print(
        df.groupby("Ticker")
        .size()
        .reindex(tickers, fill_value=0)
        .to_string()
    )

    print("\nEQUITY ACCOUNTING METHODS")
    print(df["Equity_Method"].value_counts())

    print("\nINCOME ACCOUNTING METHODS")
    print(df["Income_Accounting_Method"].value_counts())

    print("\nTTM RECONSTRUCTION METHODS")
    print(df["Income_Method"].value_counts())

    print("\nFINANCIAL SNAPSHOTS")

    print(
        df[[
            "Ticker",
            "Observation_Date",
            "Book_Equity",
            "TTM_Net_Income",
            "Income_Method",
            "Income_Accounting_Method",
            "Statement_Age_Days",
        ]].to_string(index=False)
    )

    assert not df.duplicated([
        "Ticker",
        "Observation_Date"
    ]).any()

    assert df["Statement_Age_Days"].between(
        0, MAX_STATEMENT_AGE
    ).all()

    assert (
        df["Income_Filing_Date"]
        < df["Observation_Date"]
    ).all()

    assert (
        df["Equity_Filing_Date"]
        < df["Observation_Date"]
    ).all()

    assert (
        df["Equity_Period_End"]
        == df["Income_Period_End"]
    ).all()

    print("\nTotal snapshots:", len(df))

    print("\nFinancial snapshot validation passed.")