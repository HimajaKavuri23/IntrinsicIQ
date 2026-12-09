"""
IntrinsicIQ — Valuation Sensitivity Analysis Engine
ISE 537 Final Project

Evaluates the sensitivity of historical intrinsic equity
values to alternative financial assumptions.
"""

import pandas as pd

from src.intelligence.valuation_signals import (
    generate_valuation_signal,
)

from src.data.market_history import fetch_market_history


SCENARIOS = {
    "Conservative": {
        "cost_of_equity": 0.12,
        "terminal_growth": 0.02,
        "forecast_years": 5,
        "retention_ratio": 0.40,
        "sustainable_roe": 0.12,
    },

    "Base": {
        "cost_of_equity": 0.10,
        "terminal_growth": 0.025,
        "forecast_years": 5,
        "retention_ratio": 0.40,
        "sustainable_roe": 0.15,
    },

    "Alternative": {
        "cost_of_equity": 0.08,
        "terminal_growth": 0.03,
        "forecast_years": 10,
        "retention_ratio": 0.40,
        "sustainable_roe": 0.20,
    },
}


def evaluate_valuation_scenarios(
    ticker,
    as_of_date,
    market_data
):

    results = []

    for scenario, parameters in SCENARIOS.items():

        signal = generate_valuation_signal(
            ticker,
            as_of_date,
            market_data,
            **parameters
        )

        if signal is None:
            continue

        results.append({
            "Ticker": ticker,
            "Observation_Date": pd.Timestamp(as_of_date),
            "Scenario": scenario,
            "Market_Cap": signal["Market_Cap"],
            "Intrinsic_Value": signal["Intrinsic_Value"],
            "Valuation_Gap_Pct": signal["Valuation_Gap_Pct"],
            "Cost_of_Equity": parameters["cost_of_equity"],
            "Terminal_Growth": parameters["terminal_growth"],
            "Sustainable_ROE": parameters["sustainable_roe"],
            "Forecast_Years": parameters["forecast_years"],
            "Terminal_Retention_Ratio": (
                parameters["terminal_growth"]
                / parameters["sustainable_roe"]
            ),
        })

    return pd.DataFrame(results)


def summarize_valuation_uncertainty(results):

    if results.empty:
        return pd.DataFrame()

    summary = (
        results.groupby(["Ticker", "Observation_Date"])
        .agg(
            Minimum_Valuation=("Intrinsic_Value", "min"),
            Maximum_Valuation=("Intrinsic_Value", "max"),
            Mean_Valuation=("Intrinsic_Value", "mean"),
            Minimum_Gap=("Valuation_Gap_Pct", "min"),
            Maximum_Gap=("Valuation_Gap_Pct", "max"),
            Scenario_Count=("Scenario", "nunique"),
        )
        .reset_index()
    )

    summary["Valuation_Range"] = (
        summary["Maximum_Valuation"]
        - summary["Minimum_Valuation"]
    )

    summary["Relative_Valuation_Range"] = (
        summary["Valuation_Range"]
        / summary["Mean_Valuation"]
    )

    return summary


if __name__ == "__main__":

    tickers = ["AAPL", "MSFT", "JPM", "XOM"]

    dates = [
        "2020-01-01",
        "2023-01-01",
        "2025-01-01",
    ]

    all_results = []

    for ticker in tickers:

        print(f"Processing {ticker}...")

        market_data = fetch_market_history(
            ticker,
            start="2015-01-01",
            end="2026-12-06"
        )

        for date in dates:

            results = evaluate_valuation_scenarios(
                ticker,
                date,
                market_data
            )

            if not results.empty:
                all_results.append(results)

    if not all_results:
        raise RuntimeError("No valuation results generated.")

    df = pd.concat(
        all_results,
        ignore_index=True
    )

    print("\nVALUATION SENSITIVITY RESULTS\n")

    columns = [
        "Ticker",
        "Observation_Date",
        "Scenario",
        "Market_Cap",
        "Intrinsic_Value",
        "Valuation_Gap_Pct",
    ]

    print(df[columns].to_string(index=False))

    summary = summarize_valuation_uncertainty(df)

    print("\nVALUATION UNCERTAINTY SUMMARY\n")
    print(summary.to_string(index=False))

    print("\nScenario coverage:")
    print(df.groupby("Ticker")["Scenario"].count())

    print("\nMissing values:")
    print(df.isna().sum())