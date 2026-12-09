"""
IntrinsicIQ V2 - Historical Risk-Free Rate Engine

Retrieves historical US Treasury yields from FRED
for time-aligned cost of equity estimation.
"""

from io import StringIO
from functools import lru_cache

import numpy as np
import pandas as pd
import requests


FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


@lru_cache(maxsize=8)
def fetch_risk_free_rates(
    start="2014-01-01",
    end="2026-01-01"
):

    parameters = {
        "id": "DGS10",
        "cosd": start,
        "coed": end,
    }

    response = requests.get(
        FRED_URL,
        params=parameters,
        timeout=60
    )

    response.raise_for_status()

    df = pd.read_csv(
        StringIO(response.text)
    )

    df = df.rename(columns={
        df.columns[0]: "Date",
        "DGS10": "Treasury_Yield_Pct"
    })

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df["Treasury_Yield_Pct"] = pd.to_numeric(
        df["Treasury_Yield_Pct"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["Date", "Treasury_Yield_Pct"]
    )

    df = df.sort_values("Date")

    df = df.drop_duplicates(
        subset=["Date"],
        keep="last"
    )

    df["Risk_Free_Rate"] = (
        df["Treasury_Yield_Pct"] / 100
    )

    if df.empty:
        raise RuntimeError(
            "No Treasury yield observations retrieved."
        )

    return df.reset_index(drop=True)


def historical_risk_free_rate(
    rate_data,
    as_of_date,
    maximum_age_days=10
):

    as_of_date = pd.Timestamp(as_of_date)

    available = rate_data[
        rate_data["Date"] < as_of_date
    ].sort_values("Date")

    if available.empty:
        return None

    latest = available.iloc[-1]

    age = (
        as_of_date - latest["Date"]
    ).days

    if age > maximum_age_days:
        return None

    return {
        "Risk_Free_Rate": float(
            latest["Risk_Free_Rate"]
        ),

        "Risk_Free_Rate_Pct": float(
            latest["Treasury_Yield_Pct"]
        ),

        "Risk_Free_Rate_Date": latest["Date"],

        "Rate_Age_Days": age,
    }


if __name__ == "__main__":

    rates = fetch_risk_free_rates()

    print("\nHISTORICAL TREASURY DATA")
    print(rates.head().to_string(index=False))

    print("\nTotal observations:", len(rates))

    print("\nDate range:")
    print(rates["Date"].min())
    print(rates["Date"].max())

    dates = [
        "2016-01-01",
        "2018-01-01",
        "2020-01-01",
        "2022-01-01",
        "2023-01-01",
        "2024-01-01",
        "2025-01-01",
    ]

    results = []

    for date in dates:

        result = historical_risk_free_rate(
            rates, date
        )

        if result is not None:

            results.append({
                "Observation_Date": pd.Timestamp(date),
                **result
            })

    df = pd.DataFrame(results)

    if df.empty:
        raise RuntimeError(
            "No historical risk-free rates generated."
        )

    print("\nHISTORICAL RISK-FREE RATES\n")
    print(df.to_string(index=False))

    print("\nMissing values:")
    print(df.isna().sum())

    assert len(df) == len(dates)

    assert (
        df["Risk_Free_Rate_Date"]
        < df["Observation_Date"]
    ).all()

    assert np.isfinite(
        df["Risk_Free_Rate"]
    ).all()

    print("\nHistorical risk-free rate validation passed.")