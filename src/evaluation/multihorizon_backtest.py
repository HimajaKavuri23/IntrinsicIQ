"""
IntrinsicIQ - Multi-Horizon Portfolio Evaluation
ISE 537 Final Project

Non-overlapping holding periods, transaction costs,
matched investment universes and benchmark comparisons.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.portfolio_backtest import (
    calculate_turnover,
    calculate_performance,
)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results"

INITIAL_CAPITAL = 100000
TRANSACTION_COST = 0.001
HORIZONS = [1, 3, 6, 12]

MODELS = [
    "Market_OLS",
    "Fundamental_OLS",
    "IntrinsicIQ_V1_OLS",
    "Adaptive_Gap_Only_OLS",
    "IntrinsicIQ_V2_OLS",
]


def load_predictions():

    df = pd.read_csv(
        OUTPUT / "enhanced_predictions.csv",
        parse_dates=[
            "Observation_Date",
            "Entry_Date",
            "Exit_Date",
            "Latest_Training_Exit_Date",
        ]
    )

    assert (
        df["Latest_Training_Exit_Date"]
        < df["Observation_Date"]
    ).all()

    assert not df.duplicated([
        "Ticker",
        "Observation_Date",
        "Horizon_Months",
        "Model",
    ]).any()

    return df


def select_periods(data):

    dates = []

    previous_exit = None

    for date, group in data.groupby(
        "Observation_Date", sort=True
    ):

        assert group["Entry_Date"].nunique() == 1
        assert group["Exit_Date"].nunique() == 1

        entry = group["Entry_Date"].iloc[0]
        exit_date = group["Exit_Date"].iloc[0]

        if previous_exit is not None:

            if entry < previous_exit:
                continue

            if entry != previous_exit:
                raise RuntimeError(
                    "Noncontiguous holding periods."
                )

        dates.append(date)
        previous_exit = exit_date

    return dates


def backtest(data, strategy, horizon):

    wealth = INITIAL_CAPITAL
    previous = {}
    records = []

    for date, group in data.groupby(
        "Observation_Date", sort=True
    ):

        assert group["Ticker"].is_unique

        entry = group["Entry_Date"].iloc[0]
        exit_date = group["Exit_Date"].iloc[0]

        if strategy == "SPY":

            assert np.allclose(
                group["Benchmark_Return"],
                group["Benchmark_Return"].iloc[0]
            )

            returns = {
                "SPY": float(
                    group["Benchmark_Return"].iloc[0]
                )
            }

            weights = {"SPY": 1.0}

        else:

            if strategy == "Equal_Weight":

                selected = group.copy()

            elif (
                group["Predicted_Excess_Return"]
                .nunique() < 2
            ):

                selected = group.copy()

            else:

                k = max(1, len(group) // 5)

                selected = group.sort_values(
                    ["Predicted_Excess_Return", "Ticker"],
                    ascending=[False, True]
                ).head(k)

            weights = {
                ticker: 1 / len(selected)
                for ticker in selected["Ticker"]
            }

            returns = selected.set_index(
                "Ticker"
            )["Stock_Return"].to_dict()

        turnover = calculate_turnover(
            previous, weights
        )

        cost = turnover * TRANSACTION_COST

        gross = sum(
            weights[ticker] * returns[ticker]
            for ticker in weights
        )

        net = (1 - cost) * (1 + gross) - 1

        cost_dollars = wealth * cost

        wealth *= 1 + net

        records.append({
            "Horizon_Months": horizon,
            "Strategy": strategy,
            "Observation_Date": date,
            "Entry_Date": entry,
            "Exit_Date": exit_date,
            "Number_of_Holdings": len(weights),
            "Holdings": ",".join(sorted(weights)),
            "Gross_Return": gross,
            "Net_Return": net,
            "Turnover": turnover,
            "Transaction_Cost_Dollars": cost_dollars,
            "Portfolio_Value": wealth,
        })

        previous = {
            ticker:
                weights[ticker]
                * (1 + returns[ticker])
                / (1 + gross)
            for ticker in weights
        }

    return pd.DataFrame(records)


def summarize(group, horizon):

    group = group.sort_values("Observation_Date")

    returns = group["Net_Return"].to_numpy()

    wealth = np.r_[
        INITIAL_CAPITAL,
        group["Portfolio_Value"].to_numpy()
    ]

    years = (
        group["Exit_Date"].iloc[-1]
        - group["Entry_Date"].iloc[0]
    ).days / 365.25

    annual_return = (
        (wealth[-1] / INITIAL_CAPITAL)
        ** (1 / years) - 1
    )

    frequency = 12 / horizon

    volatility = (
        returns.std(ddof=1) * np.sqrt(frequency)
        if len(returns) > 1 else np.nan
    )

    sharpe = (
        returns.mean() * frequency / volatility
        if volatility > 0 else np.nan
    )

    drawdown = (
        wealth / np.maximum.accumulate(wealth) - 1
    ).min()

    return {
        "Holding_Periods": len(group),
        "Final_Portfolio_Value": wealth[-1],
        "Cumulative_Return_Pct":
            100 * (wealth[-1] / INITIAL_CAPITAL - 1),
        "Annualized_Return_Pct":
            100 * annual_return,
        "Annualized_Volatility_Pct":
            100 * volatility,
        "Sharpe_Zero_RF": sharpe,
        "Maximum_Observed_Drawdown_Pct":
            100 * drawdown,
        "Positive_Periods_Pct":
            100 * np.mean(returns > 0),
        "Average_Turnover_Pct":
            100 * group["Turnover"].mean(),
        "Total_Transaction_Cost_Dollars":
            group["Transaction_Cost_Dollars"].sum(),
    }


if __name__ == "__main__":

    df = load_predictions()

    portfolios = []

    for horizon in HORIZONS:

        data = df[
            df["Horizon_Months"] == horizon
        ].copy()

        reference = data[
            data["Model"] == "Historical_Mean"
        ].copy()

        dates = select_periods(reference)

        reference = reference[
            reference["Observation_Date"].isin(dates)
        ]

        for date in dates:

            universe = set(
                reference.loc[
                    reference["Observation_Date"] == date,
                    "Ticker"
                ]
            )

            for model in MODELS:

                sample = data[
                    (data["Observation_Date"] == date)
                    & (data["Model"] == model)
                ]

                assert set(sample["Ticker"]) == universe

                ref = reference[
                    reference["Observation_Date"] == date
                ]

                matched = sample.merge(
                    ref,
                    on="Ticker",
                    suffixes=("_Model", "_Ref"),
                    validate="one_to_one"
                )

                for column in ["Entry_Date", "Exit_Date"]:
                    assert (
                        matched[column + "_Model"]
                        == matched[column + "_Ref"]
                    ).all()

                assert np.allclose(
                    matched["Stock_Return_Model"],
                    matched["Stock_Return_Ref"]
                )

        for strategy in ["SPY", "Equal_Weight"]:

            portfolios.append(
                backtest(reference, strategy, horizon)
            )

        for model in MODELS:

            sample = data[
                (data["Model"] == model)
                & (data["Observation_Date"].isin(dates))
            ]

            portfolios.append(
                backtest(sample, model, horizon)
            )

    portfolios = pd.concat(
        portfolios, ignore_index=True
    )

    assert np.isfinite(
        portfolios["Net_Return"]
    ).all()

    summary = pd.DataFrame([
        {
            "Horizon_Months": horizon,
            "Strategy": strategy,
            **summarize(group, horizon)
        }
        for (horizon, strategy), group
        in portfolios.groupby([
            "Horizon_Months", "Strategy"
        ])
    ])

    portfolios.to_csv(
        OUTPUT / "multihorizon_portfolios.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT / "multihorizon_portfolio_performance.csv",
        index=False
    )

    print("\nMULTI-HORIZON PORTFOLIO PERFORMANCE\n")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\nPortfolio validation completed.")
