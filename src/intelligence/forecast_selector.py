"""
IntrinsicIQ V2 - Intelligent Earnings Forecast Selection

Selects and combines earnings forecasting methods
using historically available forecast performance.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.intelligence.earnings_forecast import (
    FORECAST_METHODS,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

MIN_COMPANY_OBSERVATIONS = 5
MIN_POOLED_OBSERVATIONS = 10


def select_forecast_weights(
    evaluations,
    ticker,
    as_of_date,
    horizon=1
):

    as_of_date = pd.Timestamp(as_of_date)

    # Only use forecast errors that could have
    # been observed before the selection date.

    available = evaluations[
        (evaluations["Realization_Date"] < as_of_date)
        & (
            evaluations["Actual_Income_Filing_Date"]
            < as_of_date
        )
        & (evaluations["Horizon_Years"] == horizon)
    ].copy()

    company = available[
        available["Ticker"] == ticker
    ].copy()

    company_counts = (
        company.groupby("Method").size()
        .reindex(FORECAST_METHODS, fill_value=0)
    )

    pooled_counts = (
        available.groupby("Method").size()
        .reindex(FORECAST_METHODS, fill_value=0)
    )

    if (
        company_counts.min()
        >= MIN_COMPANY_OBSERVATIONS
    ):

        history = company
        source = "Company_History"

    elif (
        pooled_counts.min()
        >= MIN_POOLED_OBSERVATIONS
    ):

        history = available
        source = "Pooled_History"

    else:

        return pd.DataFrame({
            "Method": FORECAST_METHODS,
            "Weight": [
                1.0 if method == "Persistence" else 0.0
                for method in FORECAST_METHODS
            ],
            "Historical_SMAPE": np.nan,
            "Observations": 0,
            "Selection_Source": "Persistence_Fallback"
        })

    performance = (
        history.groupby("Method")
        .agg(
            Historical_SMAPE=("SMAPE", "mean"),
            Observations=("SMAPE", "count")
        )
        .reindex(FORECAST_METHODS)
        .reset_index()
    )

    # Inverse-error weighting with a small floor
    # to avoid division by zero.

    inverse_error = (
        1 / performance["Historical_SMAPE"]
        .clip(lower=1.0)
    )

    performance["Weight"] = (
        inverse_error / inverse_error.sum()
    )

    performance["Selection_Source"] = source

    return performance


def evaluate_dynamic_forecasts(evaluations):

    results = []

    groups = evaluations.groupby([
        "Ticker",
        "Forecast_Date",
        "Horizon_Years"
    ])

    for (ticker, date, horizon), group in groups:

        if set(group["Method"]) != set(FORECAST_METHODS):
            continue

        weights = select_forecast_weights(
            evaluations,
            ticker,
            date,
            horizon
        )

        combined = group.merge(
            weights,
            on="Method",
            validate="one_to_one"
        )

        assert np.isclose(
            combined["Weight"].sum(), 1.0
        )

        ensemble_forecast = float(
            (
                combined["Forecast_Income"]
                * combined["Weight"]
            ).sum()
        )

        selected = combined.sort_values(
            ["Weight", "Method"],
            ascending=[False, True]
        ).iloc[0]

        actual = float(
            group["Actual_Income"].iloc[0]
        )

        starting = float(
            group["Starting_Income"].iloc[0]
        )

        forecast_values = {
            "Dynamic_Selection":
                float(selected["Forecast_Income"]),

            "Weighted_Ensemble":
                ensemble_forecast,
        }

        for method, forecast in forecast_values.items():

            error = forecast - actual

            denominator = (
                abs(actual) + abs(forecast)
            )

            smape = (
                200 * abs(error) / denominator
                if denominator > 0
                else 0.0
            )

            results.append({
                "Ticker": ticker,
                "Forecast_Date": date,
                "Horizon_Years": horizon,
                "Method": method,

                "Starting_Income": starting,
                "Forecast_Income": forecast,
                "Actual_Income": actual,

                "Error": error,
                "Absolute_Error": abs(error),
                "Squared_Error": error ** 2,
                "SMAPE": smape,

                "Selected_Method":
                    selected["Method"],

                "Selection_Source":
                    selected["Selection_Source"],

                "Direction_Correct": int(
                    np.sign(forecast - starting)
                    == np.sign(actual - starting)
                ),
            })

    return pd.DataFrame(results)


if __name__ == "__main__":

    evaluations = pd.read_csv(
        OUTPUT_DIR / "earnings_forecast_evaluations.csv",
        parse_dates=[
            "Forecast_Date",
            "Realization_Date",
            "Actual_Income_Filing_Date",
        ]
    )

    dynamic = evaluate_dynamic_forecasts(
        evaluations
    )

    if dynamic.empty:
        raise RuntimeError(
            "No dynamic forecasts generated."
        )

    combined = pd.concat(
        [evaluations, dynamic],
        ignore_index=True
    )

    summary = (
        combined.groupby([
            "Method",
            "Horizon_Years"
        ])
        .agg(
            Observations=("SMAPE", "count"),
            Mean_SMAPE=("SMAPE", "mean"),
            Median_SMAPE=("SMAPE", "median"),
            MAE=("Absolute_Error", "mean"),
            MSE=("Squared_Error", "mean"),
            Directional_Accuracy=(
                "Direction_Correct", "mean"
            ),
        )
        .reset_index()
    )

    summary["MAE_Billions"] = (
        summary["MAE"] / 1e9
    )

    summary["RMSE_Billions"] = (
        np.sqrt(summary["MSE"]) / 1e9
    )

    columns = [
        "Method",
        "Horizon_Years",
        "Observations",
        "Mean_SMAPE",
        "Median_SMAPE",
        "MAE_Billions",
        "RMSE_Billions",
        "Directional_Accuracy",
    ]

    print("\nFORECAST METHOD COMPARISON\n")

    print(
        summary[columns]
        .sort_values([
            "Horizon_Years",
            "Mean_SMAPE"
        ])
        .round(4)
        .to_string(index=False)
    )

    print("\nDYNAMIC METHOD SELECTION FREQUENCY\n")

    print(
        dynamic[
            dynamic["Method"] == "Dynamic_Selection"
        ]["Selected_Method"].value_counts()
    )

    print("\nSELECTION DATA SOURCES\n")

    print(
        dynamic[
            dynamic["Method"] == "Dynamic_Selection"
        ]["Selection_Source"].value_counts()
    )

    print("\nLATEST FORECAST WEIGHTS\n")

    for ticker in sorted(
        evaluations["Ticker"].unique()
    ):

        weights = select_forecast_weights(
            evaluations,
            ticker,
            "2026-01-01",
            horizon=1
        )

        print(f"\n{ticker}")

        print(
            weights.round(4)
            .to_string(index=False)
        )

    dynamic.to_csv(
        OUTPUT_DIR / "dynamic_earnings_forecasts.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "dynamic_forecast_performance.csv",
        index=False
    )

    print("\nTotal dynamic forecast evaluations:", len(dynamic))

    print("\nForecast selection evaluation completed.")