"""
IntrinsicIQ V2 - Adaptive Cost of Equity Engine

Estimates historical company-specific discount rates
using CAPM and stabilized beta estimates.
"""

import numpy as np
import pandas as pd

from src.data.market_history import fetch_market_history

from src.data.historical_beta import (
    calculate_historical_beta,
    calculate_cost_of_equity,
)

from src.data.risk_free_rate import (
    fetch_risk_free_rates,
    historical_risk_free_rate,
)


DEFAULT_ERP = 0.05
DEFAULT_SHRINKAGE = 1 / 3


def stabilize_beta(
    raw_beta,
    shrinkage=DEFAULT_SHRINKAGE,
    target_beta=1.0
):

    if not np.isfinite(raw_beta):
        raise ValueError("Invalid historical beta.")

    if not 0 <= shrinkage <= 1:
        raise ValueError(
            "Shrinkage must be between zero and one."
        )

    adjusted_beta = (
        (1 - shrinkage) * raw_beta
        + shrinkage * target_beta
    )

    return float(adjusted_beta)


def estimate_adaptive_cost_of_equity(
    stock_data,
    benchmark_data,
    rate_data,
    as_of_date,
    equity_risk_premium=DEFAULT_ERP,
    shrinkage=DEFAULT_SHRINKAGE,
    lookback_days=252
):

    as_of_date = pd.Timestamp(as_of_date)

    if not np.isfinite(equity_risk_premium):
        raise ValueError("Invalid equity risk premium.")

    if equity_risk_premium < 0:
        raise ValueError(
            "Equity risk premium cannot be negative."
        )

    beta_result = calculate_historical_beta(
        stock_data,
        benchmark_data,
        as_of_date,
        lookback_days=lookback_days
    )

    rate_result = historical_risk_free_rate(
        rate_data,
        as_of_date
    )

    if beta_result is None or rate_result is None:
        return None

    raw_beta = beta_result["Beta"]

    adjusted_beta = stabilize_beta(
        raw_beta,
        shrinkage=shrinkage
    )

    risk_free_rate = rate_result["Risk_Free_Rate"]

    raw_cost = calculate_cost_of_equity(
        raw_beta,
        risk_free_rate,
        equity_risk_premium
    )

    adjusted_cost = calculate_cost_of_equity(
        adjusted_beta,
        risk_free_rate,
        equity_risk_premium
    )

    return {
        "Observation_Date": as_of_date,

        "Raw_Beta": raw_beta,
        "Adjusted_Beta": adjusted_beta,

        "Beta_R2": beta_result["Beta_R2"],

        "Beta_Observations":
            beta_result["Observations"],

        "Beta_Window_Start":
            beta_result["Window_Start"],

        "Beta_Window_End":
            beta_result["Window_End"],

        "Risk_Free_Rate": risk_free_rate,

        "Risk_Free_Rate_Date":
            rate_result["Risk_Free_Rate_Date"],

        "Equity_Risk_Premium":
            equity_risk_premium,

        "Beta_Shrinkage": shrinkage,

        "Raw_Cost_of_Equity": raw_cost,

        "Cost_of_Equity": adjusted_cost,

        "Cost_of_Equity_Pct":
            adjusted_cost * 100,

        "Adjustment_Bps":
            (adjusted_cost - raw_cost) * 10000,
    }


def evaluate_discount_rate_sensitivity(
    stock_data,
    benchmark_data,
    rate_data,
    as_of_date
):

    results = []

    for erp in [0.04, 0.05, 0.06]:

        for shrinkage in [0.0, 1 / 3, 0.50]:

            result = estimate_adaptive_cost_of_equity(
                stock_data,
                benchmark_data,
                rate_data,
                as_of_date,
                equity_risk_premium=erp,
                shrinkage=shrinkage
            )

            if result is not None:
                results.append(result)

    return pd.DataFrame(results)


if __name__ == "__main__":

    tickers = [
        "AAPL",
        "MSFT",
        "AMZN",
        "JPM",
        "WMT",
        "PG",
        "KO",
        "XOM",
        "CVX",
    ]

    dates = [
        "2018-01-01",
        "2020-01-01",
        "2022-01-01",
        "2024-01-01",
        "2025-01-01",
    ]

    benchmark = fetch_market_history(
        "SPY",
        start="2015-01-01",
        end="2026-01-01"
    )

    rates = fetch_risk_free_rates()

    results = []

    for ticker in tickers:

        print(f"Processing {ticker}...")

        stock = fetch_market_history(
            ticker,
            start="2015-01-01",
            end="2026-01-01"
        )

        for date in dates:

            result = estimate_adaptive_cost_of_equity(
                stock,
                benchmark,
                rates,
                date
            )

            if result is not None:

                results.append({
                    "Ticker": ticker,
                    **result
                })

    df = pd.DataFrame(results)

    if df.empty:
        raise RuntimeError(
            "No cost of equity estimates generated."
        )

    columns = [
        "Ticker",
        "Observation_Date",
        "Raw_Beta",
        "Adjusted_Beta",
        "Risk_Free_Rate",
        "Equity_Risk_Premium",
        "Raw_Cost_of_Equity",
        "Cost_of_Equity_Pct",
        "Adjustment_Bps",
    ]

    print("\nADAPTIVE COST OF EQUITY ESTIMATES\n")

    print(
        df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nCOST OF EQUITY SUMMARY BY COMPANY\n")

    print(
        df.groupby("Ticker")["Cost_of_Equity_Pct"]
        .agg(["mean", "min", "max", "std"])
        .round(4)
        .to_string()
    )

    print("\nMissing values:")
    print(df.isna().sum())

    assert len(df) == len(tickers) * len(dates)

    assert (
        df["Beta_Window_End"]
        < df["Observation_Date"]
    ).all()

    assert (
        df["Risk_Free_Rate_Date"]
        < df["Observation_Date"]
    ).all()

    assert np.isfinite(
        df["Cost_of_Equity"]
    ).all()

    print("\nTotal estimates:", len(df))

    print(
        "\nAdaptive cost of equity validation passed."
    )