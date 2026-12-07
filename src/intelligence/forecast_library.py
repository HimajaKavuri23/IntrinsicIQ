"""
IntrinsicIQ V2 - Multi-Model Earnings Forecast Library

Provides competing earnings forecasting methods
for adaptive financial intelligence.
"""

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge, TheilSenRegressor


FORECAST_MODELS = [
    "Persistence",
    "Historical_Normalization",
    "Adaptive_Growth",
    "Exponential_Smoothing",
    "Damped_Trend",
    "Robust_Linear_Trend",
    "Cyclical_Normalization",
    "Regularized_Autoregression",
]

MIN_HISTORY = 8


def prepare_history(history):

    history = (
        history.sort_values("Observation_Date")
        .drop_duplicates("Income_Period_End", keep="last")
        .sort_values("Income_Period_End")
        .copy()
    )

    history = history.dropna(
        subset=["TTM_Net_Income"]
    )

    if len(history) < MIN_HISTORY:
        return None

    values = history["TTM_Net_Income"].to_numpy(
        dtype=float
    )

    if not np.isfinite(values).all():
        return None

    return history


def regular_quarterly_history(history):

    periods = pd.PeriodIndex(
        history["Income_Period_End"],
        freq="Q"
    )

    if periods.duplicated().any():
        return False

    return np.all(
        np.diff(periods.asi8) == 1
    )


def generate_forecasts(history, horizon_years=5):

    history = prepare_history(history)

    if history is None:
        return pd.DataFrame()

    if horizon_years < 1:
        raise ValueError("Invalid forecast horizon.")

    history = history.tail(20)

    earnings = history["TTM_Net_Income"].to_numpy(
        dtype=float
    )

    current = earnings[-1]
    median = np.median(earnings)

    scale = max(
        np.median(np.abs(earnings)),
        1.0
    )

    y = earnings / scale

    regular = regular_quarterly_history(history)

    forecasts = []

    # --------------------------------------------------------
    # Historical growth estimates
    # --------------------------------------------------------

    growth_rates = []

    for i in range(4, len(earnings)):

        period_gap = (
            history["Income_Period_End"].iloc[i]
            - history["Income_Period_End"].iloc[i - 4]
        ).days

        if (
            350 <= period_gap <= 380
            and earnings[i - 4] > 0
        ):

            growth_rates.append(
                earnings[i] / earnings[i - 4] - 1
            )

    sustainable_growth = 0.025

    if len(growth_rates) >= 4:

        historical_growth = np.clip(
            np.median(growth_rates),
            -0.25,
            0.30
        )

        volatility = np.std(
            growth_rates,
            ddof=1
        )

        stability = 1 / (1 + volatility)

        adaptive_growth = (
            stability * historical_growth
            + (1 - stability) * sustainable_growth
        )

    else:

        adaptive_growth = sustainable_growth

    # --------------------------------------------------------
    # Exponential smoothing
    # --------------------------------------------------------

    level = y[0]

    for value in y[1:]:
        level = 0.35 * value + 0.65 * level

    # --------------------------------------------------------
    # Robust time trend
    # --------------------------------------------------------

    period_dates = history["Income_Period_End"]

    elapsed_years = (
        period_dates - period_dates.iloc[0]
    ).dt.days.to_numpy() / 365.25

    trend_model = TheilSenRegressor(
        random_state=42
    )

    trend_model.fit(
        elapsed_years.reshape(-1, 1),
        y
    )

    annual_slope = float(
        trend_model.coef_[0]
    )

    # --------------------------------------------------------
    # Regularized autoregression
    # --------------------------------------------------------

    ar_predictions = {}

    if regular and len(y) >= 12:

        X = []
        targets = []

        for i in range(4, len(y)):

            X.append(y[i - 4:i])
            targets.append(y[i])

        ar_model = Ridge(alpha=1.0)

        ar_model.fit(
            np.asarray(X),
            np.asarray(targets)
        )

        recursive = list(y)

        for quarter in range(
            1, horizon_years * 4 + 1
        ):

            next_value = float(
                ar_model.predict(
                    np.asarray(
                        recursive[-4:]
                    ).reshape(1, -1)
                )[0]
            )

            recursive.append(next_value)

            if quarter % 4 == 0:

                ar_predictions[quarter // 4] = (
                    next_value * scale
                )

    # --------------------------------------------------------
    # Generate annual forecasts
    # --------------------------------------------------------

    adaptive_income = current

    for year in range(1, horizon_years + 1):

        normalization_weight = min(
            year / 5,
            1.0
        )

        normalized_income = (
            (1 - normalization_weight) * current
            + normalization_weight * median
        )

        convergence = min(
            (year - 1) / 4,
            1.0
        )

        growth = (
            adaptive_growth
            + (
                sustainable_growth - adaptive_growth
            ) * convergence
        )

        if adaptive_income > 0:

            adaptive_income *= 1 + growth

        else:

            adaptive_income += (
                0.25 * (median - adaptive_income)
            )

        damped_growth = sum(
            0.8 ** i
            for i in range(1, year + 1)
        )

        damped_forecast = (
            current
            + annual_slope * scale * damped_growth
        )

        robust_forecast = float(
            trend_model.predict(
                [[elapsed_years[-1] + year]]
            )[0]
        ) * scale

        cyclical_weight = 1 - 0.5 ** year

        cyclical_forecast = (
            (1 - cyclical_weight) * current
            + cyclical_weight * median
        )

        predictions = {
            "Persistence": current,

            "Historical_Normalization":
                normalized_income,

            "Adaptive_Growth":
                adaptive_income,

            "Exponential_Smoothing":
                level * scale,

            "Damped_Trend":
                damped_forecast,

            "Robust_Linear_Trend":
                robust_forecast,

            "Cyclical_Normalization":
                cyclical_forecast,
        }

        if year in ar_predictions:

            predictions[
                "Regularized_Autoregression"
            ] = ar_predictions[year]

        for method, prediction in predictions.items():

            if not np.isfinite(prediction):
                continue

            forecasts.append({
                "Method": method,
                "Horizon_Years": year,
                "Forecast_Income": prediction,
                "Starting_Income": current,
                "History_Observations": len(history),
                "Regular_Quarterly_History": regular,
            })

    return pd.DataFrame(forecasts)


if __name__ == "__main__":

    from pathlib import Path

    root = Path(__file__).resolve().parents[2]

    panel = pd.read_csv(
        root / "results" / "v2_financial_panel.csv",
        parse_dates=[
            "Observation_Date",
            "Income_Period_End",
            "Income_Filing_Date",
        ]
    )

    results = []

    as_of_date = pd.Timestamp("2025-01-01")

    for ticker, company in panel.groupby("Ticker"):

        history = company[
            (company["Observation_Date"] <= as_of_date)
            & (company["Income_Filing_Date"] < as_of_date)
        ].copy()

        forecasts = generate_forecasts(
            history,
            horizon_years=5
        )

        if forecasts.empty:
            continue

        forecasts["Ticker"] = ticker

        forecasts["Sector"] = (
            company["Sector"].iloc[0]
        )

        forecasts["Observation_Date"] = as_of_date

        results.append(forecasts)

    if not results:
        raise RuntimeError("No forecasts generated.")

    df = pd.concat(
        results,
        ignore_index=True
    )

    assert np.isfinite(
        df["Forecast_Income"]
    ).all()

    assert not df.duplicated([
        "Ticker",
        "Method",
        "Horizon_Years"
    ]).any()

    print("\nEXPANDED FORECAST LIBRARY")

    print("Companies:", df["Ticker"].nunique())
    print("Sectors:", df["Sector"].nunique())
    print("Forecasting methods:", df["Method"].nunique())
    print("Total forecasts:", len(df))

    print("\nMODEL COVERAGE")

    print(
        df.groupby("Method")
        .agg(
            Companies=("Ticker", "nunique"),
            Forecasts=("Forecast_Income", "count")
        )
        .to_string()
    )

    print("\nSAMPLE FORECASTS ($ BILLIONS)")

    sample = df[
        df["Ticker"].isin([
            "AAPL", "MSFT", "NVDA",
            "AMZN", "JPM", "CVX"
        ])
    ]

    print(
        (
            sample.pivot(
                index=["Ticker", "Method"],
                columns="Horizon_Years",
                values="Forecast_Income"
            ) / 1e9
        ).round(3).to_string()
    )

    df.to_csv(
        root / "results" / "v2_candidate_forecasts.csv",
        index=False
    )

    print("\nForecast library validation passed.")