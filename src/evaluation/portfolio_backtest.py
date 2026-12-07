"""
IntrinsicIQ - Portfolio Backtesting and Economic Evaluation
ISE 537 Final Project

Evaluates existing walk-forward predictions using
monthly portfolio rebalancing and transaction costs.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.market_history import fetch_market_history


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

INITIAL_CAPITAL = 100000
TOP_K = 3
TRANSACTION_COST = 0.001
PERIODS_PER_YEAR = 12


def load_predictions():

    predictions = pd.read_csv(
        OUTPUT_DIR / "v2_walk_forward_predictions.csv",
        parse_dates=[
            "Observation_Date",
            "Entry_Date",
            "Exit_Date",
            "Latest_Training_Exit_Date",
        ]
    )

    assert not predictions.duplicated([
        "Ticker", "Observation_Date", "Model"
    ]).any()

    assert (
        predictions["Latest_Training_Exit_Date"]
        < predictions["Observation_Date"]
    ).all()

    return predictions


def calculate_turnover(previous, target):

    tickers = set(previous) | set(target)

    return sum(
        abs(
            target.get(ticker, 0)
            - previous.get(ticker, 0)
        )
        for ticker in tickers
    )


def backtest_strategy(data, name, equal_weight=False):

    records = []
    previous_weights = {}
    wealth = INITIAL_CAPITAL

    for date, month in data.groupby(
        "Observation_Date", sort=True
    ):

        if not equal_weight:

            if month["Predicted_Return"].nunique() < 2:
                selected = month.copy()
                signal_status = "Equal_Weight_Fallback"

            else:
                selected = month.sort_values(
                    ["Predicted_Return", "Ticker"],
                    ascending=[False, True]
                ).head(TOP_K)

                signal_status = "Ranked"

        else:

            selected = month.copy()
            signal_status = "Equal_Weight"

        weight = 1 / len(selected)

        target_weights = {
            ticker: weight
            for ticker in selected["Ticker"]
        }

        turnover = calculate_turnover(
            previous_weights,
            target_weights
        )

        cost = turnover * TRANSACTION_COST

        returns = selected.set_index(
            "Ticker"
        )["Forward_Return_1M"]

        gross_return = sum(
            target_weights[ticker] * returns[ticker]
            for ticker in target_weights
        )

        net_return = (
            (1 - cost) * (1 + gross_return) - 1
        )

        cost_dollars = wealth * cost

        wealth *= 1 + net_return

        records.append({
            "Strategy": name,
            "Observation_Date": date,
            "Entry_Date": selected["Entry_Date"].iloc[0],
            "Exit_Date": selected["Exit_Date"].iloc[0],
            "Holdings": ",".join(sorted(target_weights)),
            "Number_of_Holdings": len(selected),
            "Signal_Status": signal_status,
            "Gross_Return": gross_return,
            "Net_Return": net_return,
            "Turnover": turnover,
            "Transaction_Cost": cost,
            "Transaction_Cost_Dollars": cost_dollars,
            "Portfolio_Value": wealth,
        })

        # Account for portfolio weight drift
        # before the next monthly rebalance.

        previous_weights = {
            ticker: (
                target_weights[ticker]
                * (1 + returns[ticker])
                / (1 + gross_return)
            )
            for ticker in target_weights
        }

    return pd.DataFrame(records)


def backtest_spy(reference):

    market = fetch_market_history(
        "SPY",
        start="2021-12-01",
        end="2026-01-01"
    )

    market["Date"] = pd.to_datetime(market["Date"])

    prices = market.set_index("Date")["Adj Close"]

    wealth = INITIAL_CAPITAL
    records = []

    for index, row in reference.reset_index(
        drop=True
    ).iterrows():

        entry = row["Entry_Date"]
        exit_date = row["Exit_Date"]

        gross_return = (
            prices.loc[exit_date]
            / prices.loc[entry] - 1
        )

        turnover = 1.0 if index == 0 else 0.0

        cost = turnover * TRANSACTION_COST

        net_return = (
            (1 - cost) * (1 + gross_return) - 1
        )

        cost_dollars = wealth * cost

        wealth *= 1 + net_return

        records.append({
            "Strategy": "SPY_Buy_and_Hold",
            "Observation_Date": row["Observation_Date"],
            "Entry_Date": entry,
            "Exit_Date": exit_date,
            "Holdings": "SPY",
            "Number_of_Holdings": 1,
            "Signal_Status": "Passive",
            "Gross_Return": gross_return,
            "Net_Return": net_return,
            "Turnover": turnover,
            "Transaction_Cost": cost,
            "Transaction_Cost_Dollars": cost_dollars,
            "Portfolio_Value": wealth,
        })

    return pd.DataFrame(records)


def calculate_performance(group):

    group = group.sort_values("Observation_Date")

    returns = group["Net_Return"].to_numpy()

    wealth = np.concatenate([
        [INITIAL_CAPITAL],
        group["Portfolio_Value"].to_numpy()
    ])

    months = len(returns)

    cumulative_return = (
        wealth[-1] / INITIAL_CAPITAL - 1
    )

    annualized_return = (
        (wealth[-1] / INITIAL_CAPITAL)
        ** (12 / months) - 1
    )

    volatility = (
        np.std(returns, ddof=1) * np.sqrt(12)
    )

    # Zero risk-free rate convention.
    sharpe = (
        np.mean(returns) * 12 / volatility
        if volatility > 0 else np.nan
    )

    downside_deviation = (
        np.sqrt(
            np.mean(np.minimum(returns, 0) ** 2)
        ) * np.sqrt(12)
    )

    sortino = (
        np.mean(returns) * 12 / downside_deviation
        if downside_deviation > 0 else np.nan
    )

    running_peak = np.maximum.accumulate(wealth)

    drawdowns = wealth / running_peak - 1

    max_drawdown = drawdowns.min()

    calmar = (
        annualized_return / abs(max_drawdown)
        if max_drawdown < 0 else np.nan
    )

    return {
        "Months": months,
        "Final_Portfolio_Value": wealth[-1],
        "Cumulative_Return_Pct": cumulative_return * 100,
        "Annualized_Return_Pct": annualized_return * 100,
        "Annualized_Volatility_Pct": volatility * 100,
        "Sharpe_Zero_RF": sharpe,
        "Sortino_Zero_Target": sortino,
        "Maximum_Drawdown_Pct": max_drawdown * 100,
        "Calmar_Ratio": calmar,
        "Positive_Months_Pct": 100 * np.mean(returns > 0),
        "Average_Monthly_Turnover_Pct":
            group["Turnover"].mean() * 100,
        "Total_Transaction_Cost_Dollars":
            group["Transaction_Cost_Dollars"].sum(),
        "Fallback_Months": (
            group["Signal_Status"] == "Equal_Weight_Fallback"
        ).sum(),
    }


def evaluate_benchmark_relative(portfolios):

    spy = portfolios[
        portfolios["Strategy"] == "SPY_Buy_and_Hold"
    ].set_index("Observation_Date")["Net_Return"]

    equal_weight = portfolios[
        portfolios["Strategy"] == "Equal_Weight"
    ].set_index("Observation_Date")["Net_Return"]

    records = []

    for strategy, group in portfolios.groupby("Strategy"):

        returns = group.set_index(
            "Observation_Date"
        )["Net_Return"]

        for name, benchmark in [
            ("SPY", spy),
            ("Equal_Weight", equal_weight),
        ]:

            aligned = pd.concat(
                [returns, benchmark],
                axis=1,
                join="inner"
            ).dropna()

            active = (
                aligned.iloc[:, 0]
                - aligned.iloc[:, 1]
            )

            tracking_error = (
                active.std() * np.sqrt(12)
            )

            information_ratio = (
                active.mean() * 12 / tracking_error
                if tracking_error > 0 else np.nan
            )

            records.append({
                "Strategy": strategy,
                "Benchmark": name,
                "Annualized_Active_Return_Pct":
                    active.mean() * 12 * 100,
                "Tracking_Error_Pct":
                    tracking_error * 100,
                "Information_Ratio":
                    information_ratio,
                "Outperformance_Months_Pct":
                    100 * (active > 0).mean(),
            })

    return pd.DataFrame(records)


if __name__ == "__main__":

    predictions = load_predictions()

    reference = predictions[
        predictions["Model"] == "M0_Historical_Mean"
    ].copy()

    # Verify consistent execution dates and
    # comparable investment opportunities.

    for date, month in predictions.groupby(
        "Observation_Date"
    ):

        assert month["Entry_Date"].nunique() == 1
        assert month["Exit_Date"].nunique() == 1

        universe = set(
            month.loc[
                month["Model"] == "M0_Historical_Mean",
                "Ticker"
            ]
        )

        for _, group in month.groupby("Model"):
            assert set(group["Ticker"]) == universe

    periods = (
        reference[[
            "Observation_Date",
            "Entry_Date",
            "Exit_Date",
        ]]
        .drop_duplicates()
        .sort_values("Observation_Date")
        .reset_index(drop=True)
    )

    assert (
        periods["Exit_Date"].iloc[:-1].to_numpy()
        == periods["Entry_Date"].iloc[1:].to_numpy()
    ).all(), "Noncontiguous investment periods."

    strategies = [
        backtest_strategy(
            reference,
            "Equal_Weight",
            equal_weight=True
        )
    ]

    for model in [
        "M1_Market_OLS",
        "M2_Fundamental_OLS",
        "M4_Fundamental_LASSO",
        "M5_IntrinsicIQ_V1_LASSO",
        "M6_IntrinsicIQ_V2_LASSO",
    ]:

        print(f"Backtesting {model}...")

        data = predictions[
            predictions["Model"] == model
        ]

        assert not data.empty

        strategies.append(
            backtest_strategy(data, model)
        )

    strategies.append(backtest_spy(periods))

    portfolios = pd.concat(
        strategies,
        ignore_index=True
    )

    assert not portfolios.duplicated([
        "Strategy", "Observation_Date"
    ]).any()

    assert (
        portfolios.groupby("Strategy")
        .size().nunique() == 1
    )

    assert np.isfinite(
        portfolios["Net_Return"]
    ).all()

    performance = pd.DataFrame([
        {
            "Strategy": name,
            **calculate_performance(group)
        }
        for name, group in portfolios.groupby("Strategy")
    ])

    relative = evaluate_benchmark_relative(portfolios)

    print("\nBACKTEST CONFIGURATION")
    print("Initial capital:", INITIAL_CAPITAL)
    print("Top-ranked holdings:", TOP_K)
    print("Transaction cost:", TRANSACTION_COST)
    print("Rebalancing: Monthly")

    print("\nPORTFOLIO PERFORMANCE")

    print(
        performance.sort_values(
            "Annualized_Return_Pct",
            ascending=False
        ).round(4).to_string(index=False)
    )

    print("\nBENCHMARK-RELATIVE PERFORMANCE")

    print(
        relative.round(4).to_string(index=False)
    )

    portfolios.to_csv(
        OUTPUT_DIR / "portfolio_monthly_returns.csv",
        index=False
    )

    performance.to_csv(
        OUTPUT_DIR / "portfolio_performance.csv",
        index=False
    )

    relative.to_csv(
        OUTPUT_DIR / "portfolio_benchmark_comparison.csv",
        index=False
    )

    print("\nStrategies:", portfolios["Strategy"].nunique())

    print(
        "Backtest months:",
        portfolios["Observation_Date"].nunique()
    )

    print("\nPortfolio backtesting completed.")