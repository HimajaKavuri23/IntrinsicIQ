"""
IntrinsicIQ - Historical Equity Accounting Resolver

Resolves parent-company equity across historical
reporting periods with accounting provenance.
"""

import numpy as np
import pandas as pd

from src.data.historical_fundamentals import (
    extract_financial_metric,
    available_as_of,
)


TOTAL_EQUITY_TAG = (
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
)

MINORITY_TAGS = [
    "MinorityInterest",
    "NoncontrollingInterestInConsolidatedEntity",
]

MAX_STATEMENT_AGE = 180


def resolve_equity_candidates(facts, as_of_date):

    as_of_date = pd.Timestamp(as_of_date)

    candidates = []

    direct = available_as_of(
        extract_financial_metric(
            facts,
            "StockholdersEquity"
        ),
        as_of_date
    )

    for _, row in direct.iterrows():

        candidates.append({
            "val": float(row["val"]),
            "end": row["end"],
            "filed": row["filed"],
            "method": "Direct_Parent_Equity",
            "priority": 1,
        })

    total = available_as_of(
        extract_financial_metric(
            facts,
            TOTAL_EQUITY_TAG
        ),
        as_of_date
    )

    for tag in MINORITY_TAGS:

        minority = available_as_of(
            extract_financial_metric(
                facts,
                tag
            ),
            as_of_date
        )

        if total.empty or minority.empty:
            continue

        matched = total.merge(
            minority,
            on=["end", "filed", "accn"],
            suffixes=("_total", "_minority")
        )

        for _, row in matched.iterrows():

            candidates.append({
                "val": float(
                    row["val_total"]
                    - row["val_minority"]
                ),
                "end": row["end"],
                "filed": row["filed"],
                "method": "Total_Equity_Minus_NCI",
                "priority": 2,
            })

    if not candidates:
        return pd.DataFrame()

    records = pd.DataFrame(candidates)

    records["Age_Days"] = (
        as_of_date - records["end"]
    ).dt.days

    records = records[
        records["Age_Days"].between(
            0, MAX_STATEMENT_AGE
        )
        & np.isfinite(records["val"])
        & (records["filed"] < as_of_date)
    ].copy()

    records = (
        records.sort_values(
            ["end", "filed", "priority"],
            ascending=[False, False, True]
        )
        .drop_duplicates(
            subset=["end"],
            keep="first"
        )
        .reset_index(drop=True)
    )

    return records


def resolve_parent_equity(
    facts,
    as_of_date,
    period_end=None
):

    candidates = resolve_equity_candidates(
        facts,
        as_of_date
    )

    if candidates.empty:
        return None

    if period_end is not None:

        candidates = candidates[
            candidates["end"]
            == pd.Timestamp(period_end)
        ]

    if candidates.empty:
        return None

    selected = candidates.iloc[0]

    return {
        "val": float(selected["val"]),
        "end": selected["end"],
        "filed": selected["filed"],
        "method": selected["method"],
    }