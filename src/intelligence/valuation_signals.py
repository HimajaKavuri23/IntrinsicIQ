"""
IntrinsicIQ — Historical Valuation Signal Engine
ISE 537 Final Project

Estimates historical intrinsic equity values using
the Residual Income Model and generates valuation gaps.
"""

import numpy as np
import pandas as pd

from src.data.point_in_time import build_financial_snapshot
from src.data.market_cap import calculate_market_cap
from src.data.market_history import fetch_market_history


def residual_income_valuation(
    book_equity,
    net_income,
    cost_of_equity=0.10,
    terminal_growth=0.025,
    forecast_years=5,
    retention_ratio=0.40,
    sustainable_roe=0.15
):

    if not np.isfinite([book_equity, net_income]).all():
        return None

    if book_equity <= 0:
        return None

    if not 0 <= terminal_growth < cost_of_equity:
        raise ValueError(
            "Terminal growth must be below cost of equity."
        )

    if forecast_years < 1:
        raise ValueError("Forecast years must be positive.")

    if not 0 <= retention_ratio <= 1:
        raise ValueError("Retention ratio must be between 0 and 1.")

    historical_roe = net_income / book_equity

    # Limit extreme ROE assumptions.
    starting_roe = np.clip(
        historical_roe, -0.20, 0.40
    )

    current_book = book_equity
    pv_residual_income = 0.0

    forecasts = []

    for year in range(1, forecast_years + 1):

        # Gradually converge toward sustainable ROE.
        forecast_roe = (
            starting_roe
            + (sustainable_roe - starting_roe)
            * year / forecast_years
        )

        forecast_income = forecast_roe * current_book

        residual_income = (
            forecast_income
            - cost_of_equity * current_book
        )

        discounted_ri = (
            residual_income
            / (1 + cost_of_equity) ** year
        )

        pv_residual_income += discounted_ri

        ending_book = (
            current_book
            + retention_ratio * forecast_income
        )

        forecasts.append({
            "Year": year,
            "Beginning_Book_Equity": current_book,
            "Forecast_ROE": forecast_roe,
            "Forecast_Net_Income": forecast_income,
            "Residual_Income": residual_income,
            "Discounted_RI": discounted_ri,
            "Ending_Book_Equity": ending_book
        })

        current_book = ending_book

    # Terminal residual income.
    terminal_ri = (
        sustainable_roe - cost_of_equity
    ) * current_book

    terminal_value = (
        terminal_ri
        / (cost_of_equity - terminal_growth)
    )

    pv_terminal_value = (
        terminal_value
        / (1 + cost_of_equity) ** forecast_years
    )

    intrinsic_value = (
        book_equity
        + pv_residual_income
        + pv_terminal_value
    )

    return {
        "Intrinsic_Value": intrinsic_value,
        "Historical_ROE": historical_roe,
        "Starting_ROE": starting_roe,
        "PV_Residual_Income": pv_residual_income,
        "PV_Terminal_Value": pv_terminal_value,
        "Cost_of_Equity": cost_of_equity,
        "Terminal_Growth": terminal_growth,
        "Forecasts": pd.DataFrame(forecasts)
    }


def generate_valuation_signal(
    ticker,
    as_of_date,
    market_data,
    **valuation_parameters
):

    financials = build_financial_snapshot(
        ticker, as_of_date
    )

    market = calculate_market_cap(
        ticker, as_of_date, market_data
    )

    if financials is None or market is None:
        return None

    valuation = residual_income_valuation(
        book_equity=financials["Book_Equity"],
        net_income=financials["TTM_Net_Income"],
        **valuation_parameters
    )

    if valuation is None:
        return None

    intrinsic_value = valuation["Intrinsic_Value"]
    market_cap = market["Market_Cap"]

    if market_cap <= 0:
        return None

    valuation_gap = (
        intrinsic_value - market_cap
    ) / market_cap

    return {
        **financials,
        **market,
        "Intrinsic_Value": intrinsic_value,
        "Valuation_Gap": valuation_gap,
        "Valuation_Gap_Pct": valuation_gap * 100,
        "Starting_ROE": valuation["Starting_ROE"],
        "PV_Residual_Income": valuation["PV_Residual_Income"],
        "PV_Terminal_Value": valuation["PV_Terminal_Value"],
        "Cost_of_Equity": valuation["Cost_of_Equity"],
        "Terminal_Growth": valuation["Terminal_Growth"]
    }


if __name__ == "__main__":

    ticker = "AAPL"

    market_data = fetch_market_history(
        ticker,
        start="2015-01-01",
        end="2026-12-06"
    )

    dates = [
        "2018-01-01",
        "2019-01-01",
        "2020-01-01",
        "2021-01-01",
        "2022-01-01",
        "2023-01-01",
        "2024-01-01",
        "2025-01-01"
    ]

    results = []

    for date in dates:

        signal = generate_valuation_signal(
            ticker,
            date,
            market_data
        )

        if signal is not None:
            results.append(signal)

    df = pd.DataFrame(results)

    columns = [
        "Ticker",
        "Observation_Date",
        "Book_Equity",
        "TTM_Net_Income",
        "ROE",
        "Market_Cap",
        "Intrinsic_Value",
        "Valuation_Gap_Pct"
    ]

    print("\nHISTORICAL VALUATION SIGNALS\n")
    print(df[columns].to_string(index=False))

    print("\nMissing values:")
    print(df[columns].isna().sum())

    assert np.isfinite(
        df["Valuation_Gap"]
    ).all()

    print("\nValuation signal validation passed.")