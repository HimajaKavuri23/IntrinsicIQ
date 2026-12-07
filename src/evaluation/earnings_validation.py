"""
IntrinsicIQ V2 - Historical Earnings Forecast Validation

Evaluates competing earnings forecasting methods
against subsequently reported financial results.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.financial_history import (
    calculate_earnings_profile,
)

from src.data.point_in_time import (
    build_financial_snapshot,
)

from src.intelligence.earnings_forecast import (
    forecast_earnings,
    FORECAST_METHODS,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

TICKERS = [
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

FORECAST_DATES = pd.date_range(
    start="2018-01-01",
    end="2024-01-01",
    freq="YS"
)

HORIZONS = [1, 2, 3]

EVALUATION_END = pd.Timestamp("2025-12-31")


def evaluate_company(ticker):

    results = []

    for date in FORECAST_DATES:

        profile = calculate_earnings_profile(
            ticker,
            date
        )

        if profile is None:
            continue

        starting_income = profile[
            "Current_TTM_Income"
        ]

        starting_snapshot = build_financial_snapshot(
            ticker,
            date
        )

        if starting_snapshot is None:
            continue

        for horizon in HORIZONS:

            realization_date = (
                date + pd.DateOffset(years=horizon)
            )

            if realization_date > EVALUATION_END:
                continue

            actual_snapshot = build_financial_snapshot(
                ticker,
                realization_date
            )

            if actual_snapshot is None:
                continue

            # Require approximately matching fiscal
            # reporting periods across the horizon.

            expected_period = (
                starting_snapshot["Income_Period_End"]
                + pd.DateOffset(years=horizon)
            )

            actual_period = actual_snapshot[
                "Income_Period_End"
            ]

            period_difference = abs(
                (actual_period - expected_period).days
            )

            if period_difference > 15:
                continue

            actual_income = actual_snapshot[
                "TTM_Net_Income"
            ]

            for method in FORECAST_METHODS:

                forecast = forecast_earnings(
                    profile,
                    method=method,
                    forecast_years=5
                )

                if forecast.empty:
                    continue

                predicted_income = float(
                    forecast.loc[
                        forecast["Year"] == horizon,
                        "Forecast_Earnings"
                    ].iloc[0]
                )

                error = predicted_income - actual_income

                # Symmetric percentage error remains
                # defined when earnings are negative.

                denominator = (
                    abs(actual_income)
                    + abs(predicted_income)
                )

                smape = (
                    200 * abs(error) / denominator
                    if denominator > 0
                    else 0.0
                )

                results.append({
                    "Ticker": ticker,
                    "Forecast_Date": date,
                    "Realization_Date": realization_date,
                    "Horizon_Years": horizon,
                    "Method": method,

                    "Starting_Income": starting_income,
                    "Forecast_Income": predicted_income,
                    "Actual_Income": actual_income,

                    "Error": error,
                    "Absolute_Error": abs(error),
                    "Squared_Error": error ** 2,
                    "SMAPE": smape,

                    "Direction_Correct": int(
                        np.sign(
                            predicted_income - starting_income
                        )
                        == np.sign(
                            actual_income - starting_income
                        )
                    ),

                    "Forecast_Income_Filing_Date":
                        profile["Latest_Income_Filing_Date"],

                    "Actual_Income_Filing_Date":
                        actual_snapshot["Income_Filing_Date"],

                    "Actual_Income_Period_End":
                        actual_period,
                })

    return pd.DataFrame(results)


def summarize_performance(results):

    summary = (
        results.groupby(
            ["Method", "Horizon_Years"]
        )
        .agg(
            Observations=("Error", "count"),
            MAE=("Absolute_Error", "mean"),
            MSE=("Squared_Error", "mean"),
            Mean_SMAPE=("SMAPE", "mean"),
            Median_SMAPE=("SMAPE", "median"),
            Mean_Error=("Error", "mean"),
            Directional_Accuracy=(
                "Direction_Correct", "mean"
            ),
        )
        .reset_index()
    )

    summary["RMSE"] = np.sqrt(summary["MSE"])

    summary["MAE_Billions"] = (
        summary["MAE"] / 1e9
    )

    summary["RMSE_Billions"] = (
        summary["RMSE"] / 1e9
    )

    return summary


if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    datasets = []

    for ticker in TICKERS:

        print(f"Evaluating {ticker}...")

        company_results = evaluate_company(
            ticker
        )

        if not company_results.empty:

            datasets.append(company_results)

            print(
                "Forecast evaluations:",
                len(company_results)
            )

    if not datasets:
        raise RuntimeError(
            "No earnings forecast evaluations generated."
        )

    results = pd.concat(
        datasets,
        ignore_index=True
    )

    # Verify historical information availability.

    assert (
        results["Forecast_Income_Filing_Date"]
        < results["Forecast_Date"]
    ).all()

    assert (
        results["Actual_Income_Filing_Date"]
        < results["Realization_Date"]
    ).all()

    assert (
        results["Realization_Date"]
        > results["Forecast_Date"]
    ).all()

    assert not results.duplicated([
        "Ticker",
        "Forecast_Date",
        "Horizon_Years",
        "Method",
    ]).any()

    # Require identical evaluation observations
    # for all competing methods.

    method_counts = results.groupby([
        "Ticker",
        "Forecast_Date",
        "Horizon_Years"
    ])["Method"].nunique()

    assert (
        method_counts == len(FORECAST_METHODS)
    ).all()

    summary = summarize_performance(results)

    columns = [
        "Method",
        "Horizon_Years",
        "Observations",
        "MAE_Billions",
        "RMSE_Billions",
        "Mean_SMAPE",
        "Median_SMAPE",
        "Directional_Accuracy",
    ]

    print("\nEARNINGS FORECAST PERFORMANCE\n")

    print(
        summary[columns]
        .sort_values([
            "Horizon_Years",
            "Mean_SMAPE"
        ])
        .round(4)
        .to_string(index=False)
    )

    company_summary = (
        results.groupby(["Ticker", "Method"])
        .agg(
            Observations=("Error", "count"),
            Mean_SMAPE=("SMAPE", "mean"),
            Median_SMAPE=("SMAPE", "median"),
        )
        .reset_index()
    )

    print("\nCOMPANY-LEVEL FORECAST PERFORMANCE\n")

    print(
        company_summary.round(4)
        .to_string(index=False)
    )

    best_methods = (
        summary.sort_values("Mean_SMAPE")
        .groupby("Horizon_Years")
        .first()
        .reset_index()
    )

    print("\nLOWEST HISTORICAL FORECAST ERROR BY HORIZON\n")

    print(
        best_methods[
            [
                "Horizon_Years",
                "Method",
                "Mean_SMAPE",
                "Observations",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    results.to_csv(
        OUTPUT_DIR / "earnings_forecast_evaluations.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "earnings_forecast_performance.csv",
        index=False
    )

    company_summary.to_csv(
        OUTPUT_DIR / "company_earnings_performance.csv",
        index=False
    )

    print("\nTotal forecast evaluations:", len(results))

    print("\nMissing values:")
    print(results.isna().sum())

    print("\nEarnings forecast evaluation completed.")