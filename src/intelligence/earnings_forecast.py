"""
IntrinsicIQ V2 - Adaptive Earnings Forecasting Engine

Constructs competing company-specific earnings forecasts
using historically available financial information.
"""

import numpy as np
import pandas as pd

from src.data.financial_history import (
    calculate_earnings_profile,
)


FORECAST_METHODS = [
    "Persistence",
    "Historical_Normalization",
    "Adaptive_Growth",
]


def estimate_adaptive_growth(
    profile,
    sustainable_growth=0.025
):

    historical_growth = profile[
        "Median_Earnings_Growth"
    ]

    growth_volatility = profile[
        "Earnings_Growth_Volatility"
    ]

    if not np.isfinite(
        [historical_growth, growth_volatility]
    ).all():
        return sustainable_growth, 0.0

    # Reduce reliance on unstable historical growth.
    stability_weight = (
        1 / (1 + growth_volatility)
    )

    # Bound extreme historical growth estimates.
    bounded_growth = np.clip(
        historical_growth,
        -0.25,
        0.30
    )

    adaptive_growth = (
        stability_weight * bounded_growth
        + (1 - stability_weight)
        * sustainable_growth
    )

    return (
        float(adaptive_growth),
        float(stability_weight)
    )


def forecast_earnings(
    profile,
    method="Adaptive_Growth",
    forecast_years=5,
    sustainable_growth=0.025
):

    if method not in FORECAST_METHODS:
        raise ValueError(
            f"Unsupported forecast method: {method}"
        )

    if forecast_years < 1:
        raise ValueError(
            "Forecast horizon must be positive."
        )

    current_income = float(
        profile["Current_TTM_Income"]
    )

    median_income = float(
        profile["Median_Historical_Income"]
    )

    if not np.isfinite(
        [current_income, median_income]
    ).all():
        return pd.DataFrame()

    adaptive_growth, stability_weight = (
        estimate_adaptive_growth(
            profile,
            sustainable_growth
        )
    )

    previous_income = current_income

    forecasts = []

    for year in range(1, forecast_years + 1):

        if method == "Persistence":

            forecast_income = current_income

        elif method == "Historical_Normalization":

            normalization_weight = (
                year / forecast_years
            )

            forecast_income = (
                (1 - normalization_weight)
                * current_income
                + normalization_weight
                * median_income
            )

        else:

            # Gradually converge toward sustainable
            # long-term earnings growth.

            if forecast_years == 1:
                convergence = 0.0
            else:
                convergence = (
                    (year - 1)
                    / (forecast_years - 1)
                )

            forecast_growth = (
                adaptive_growth
                + (
                    sustainable_growth
                    - adaptive_growth
                ) * convergence
            )

            if previous_income > 0:

                forecast_income = (
                    previous_income
                    * (1 + forecast_growth)
                )

            else:

                # Percentage growth is unsuitable
                # when starting earnings are negative.
                forecast_income = (
                    previous_income
                    + 0.25 * (
                        median_income
                        - previous_income
                    )
                )

        implied_growth = (
            forecast_income / previous_income - 1
            if previous_income > 0
            else np.nan
        )

        forecasts.append({
            "Year": year,
            "Method": method,

            "Beginning_Earnings":
                previous_income,

            "Forecast_Earnings":
                forecast_income,

            "Implied_Earnings_Growth":
                implied_growth,

            "Adaptive_Starting_Growth":
                adaptive_growth,

            "Growth_Stability_Weight":
                stability_weight,
        })

        previous_income = forecast_income

    return pd.DataFrame(forecasts)


def compare_earnings_forecasts(
    ticker,
    as_of_date,
    forecast_years=5
):

    profile = calculate_earnings_profile(
        ticker,
        as_of_date
    )

    if profile is None:
        return pd.DataFrame()

    results = []

    for method in FORECAST_METHODS:

        forecast = forecast_earnings(
            profile,
            method=method,
            forecast_years=forecast_years
        )

        if forecast.empty:
            continue

        forecast["Ticker"] = ticker

        forecast["Observation_Date"] = (
            pd.Timestamp(as_of_date)
        )

        forecast["Current_TTM_Income"] = (
            profile["Current_TTM_Income"]
        )

        forecast["Latest_Income_Filing_Date"] = (
            profile["Latest_Income_Filing_Date"]
        )

        results.append(forecast)

    if not results:
        return pd.DataFrame()

    return pd.concat(
        results,
        ignore_index=True
    )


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

    as_of_date = "2025-01-01"

    results = []

    for ticker in tickers:

        print(f"Processing {ticker}...")

        forecast = compare_earnings_forecasts(
            ticker,
            as_of_date
        )

        if not forecast.empty:
            results.append(forecast)

    if not results:
        raise RuntimeError(
            "No earnings forecasts generated."
        )

    df = pd.concat(
        results,
        ignore_index=True
    )

    summary = df.pivot(
        index=["Ticker", "Method"],
        columns="Year",
        values="Forecast_Earnings"
    ) / 1e9

    print("\nFIVE-YEAR EARNINGS FORECASTS ($ BILLIONS)\n")

    print(
        summary.round(3).to_string()
    )

    assumptions = df[
        [
            "Ticker",
            "Adaptive_Starting_Growth",
            "Growth_Stability_Weight",
        ]
    ].drop_duplicates()

    print("\nADAPTIVE FORECAST ASSUMPTIONS\n")

    print(
        assumptions.round(4)
        .to_string(index=False)
    )

    print("\nFORECAST COVERAGE")

    print(
        df.groupby(["Ticker", "Method"])
        .size()
        .to_string()
    )

    assert np.isfinite(
        df["Forecast_Earnings"]
    ).all()

    assert (
        df["Latest_Income_Filing_Date"]
        < df["Observation_Date"]
    ).all()

    assert not df.duplicated(
        ["Ticker", "Method", "Year"]
    ).any()

    print("\nTotal forecast observations:", len(df))

    print("\nEarnings forecast validation passed.")