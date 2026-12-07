"""
IntrinsicIQ V2 - Integrated Adaptive Valuation Intelligence

Combines:
- Multi-model earnings forecasting
- Historically informed forecast weighting
- Company-specific cost of equity
- Residual income valuation
- Forecast uncertainty and reliability assessment
"""

from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

from src.data.cost_of_equity import (
    estimate_adaptive_cost_of_equity,
)

from src.data.market_cap import calculate_market_cap
from src.data.market_history import fetch_market_history
from src.data.risk_free_rate import fetch_risk_free_rates

from src.intelligence.forecast_library import (
    generate_forecasts,
)

from src.evaluation.forecast_validation import (
    select_weights,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

DEFAULT_RETENTION = 0.40
DEFAULT_TERMINAL_GROWTH = 0.025
DEFAULT_ERP = 0.05

FORECAST_YEARS = 5


# ============================================================
# 1. LOAD HISTORICAL FINANCIAL INTELLIGENCE
# ============================================================

@lru_cache(maxsize=1)
def load_financial_panel():

    return pd.read_csv(
        OUTPUT_DIR / "v2_financial_panel.csv",
        parse_dates=[
            "Observation_Date",
            "Income_Period_End",
            "Income_Filing_Date",
            "Equity_Filing_Date",
        ]
    )


@lru_cache(maxsize=1)
def load_forecast_evaluations():

    evaluations = pd.read_csv(
        OUTPUT_DIR / "v2_forecast_evaluations.csv",
        parse_dates=[
            "Forecast_Date",
            "Realization_Date",
            "Actual_Filing_Date",
        ]
    )

    return evaluations


def get_company_history(ticker, as_of_date):

    panel = load_financial_panel()

    as_of_date = pd.Timestamp(as_of_date)

    history = panel[
        (panel["Ticker"] == ticker)
        & (panel["Observation_Date"] <= as_of_date)
        & (panel["Income_Filing_Date"] < as_of_date)
        & (panel["Equity_Filing_Date"] < as_of_date)
    ].copy()

    return history.sort_values("Observation_Date")


# ============================================================
# 2. INTELLIGENT EARNINGS FORECASTING
# ============================================================

def generate_intelligent_forecast(
    ticker,
    as_of_date,
    forecast_years=FORECAST_YEARS
):

    as_of_date = pd.Timestamp(as_of_date)

    history = get_company_history(
        ticker,
        as_of_date
    )

    if history.empty:
        return None

    current = history.iloc[-1]

    financial_age = (
        as_of_date - current["Income_Period_End"]
    ).days

    if not 0 <= financial_age <= 180:
        return None

    candidates = generate_forecasts(
        history,
        horizon_years=forecast_years
    )

    if candidates.empty:
        return None

    evaluations = load_forecast_evaluations()

    sector = current["Sector"]

    held_out_tickers = set(
        evaluations.loc[
            evaluations["Held_Out_Company"] == True,
            "Ticker"
        ]
    )

    held_out_company = ticker in held_out_tickers

    results = []

    for year in range(1, forecast_years + 1):

        group = candidates[
            candidates["Horizon_Years"] == year
        ].copy()

        if group.empty:
            return None

        methods = group["Method"].tolist()

        weights, source = select_weights(
            evaluations,
            ticker,
            sector,
            as_of_date,
            year,
            methods,
            held_out_company
        )

        group["Weight"] = (
            group["Method"].map(weights)
        )

        assert group["Weight"].notna().all()

        assert np.isclose(
            group["Weight"].sum(),
            1.0
        )

        prediction = float(
            (
                group["Forecast_Income"]
                * group["Weight"]
            ).sum()
        )

        dispersion = float(
            np.sqrt(
                np.sum(
                    group["Weight"]
                    * (
                        group["Forecast_Income"]
                        - prediction
                    ) ** 2
                )
            )
        )

        selected_model = max(
            weights,
            key=weights.get
        )

        results.append({
            "Year": year,
            "Forecast_Earnings": prediction,
            "Forecast_Dispersion": dispersion,
            "Minimum_Candidate_Forecast":
                group["Forecast_Income"].min(),
            "Maximum_Candidate_Forecast":
                group["Forecast_Income"].max(),
            "Selected_Model": selected_model,
            "Selection_Source": source,
            "Candidate_Models": len(group),
        })

    forecasts = pd.DataFrame(results)

    assert np.isfinite(
        forecasts["Forecast_Earnings"]
    ).all()

    return {
        "Ticker": ticker,
        "Sector": sector,
        "Observation_Date": as_of_date,

        "Current_Book_Equity":
            float(current["Book_Equity"]),

        "Current_TTM_Income":
            float(current["TTM_Net_Income"]),

        "Current_ROE":
            float(current["ROE"]),

        "Income_Filing_Date":
            current["Income_Filing_Date"],

        "Equity_Filing_Date":
            current["Equity_Filing_Date"],

        "Income_Period_End":
            current["Income_Period_End"],

        "Forecasts": forecasts,

        "Held_Out_Company":
            held_out_company,
    }


# ============================================================
# 3. RESIDUAL INCOME VALUATION
# ============================================================

def adaptive_residual_income_valuation(
    book_equity,
    earnings_forecasts,
    cost_of_equity,
    retention_ratio=DEFAULT_RETENTION,
    terminal_growth=DEFAULT_TERMINAL_GROWTH
):

    if not np.isfinite([
        book_equity,
        cost_of_equity,
        terminal_growth
    ]).all():
        return None

    if book_equity <= 0:
        return None

    if cost_of_equity <= terminal_growth:
        return None

    if terminal_growth < 0:
        return None

    if not 0 <= retention_ratio <= 1:
        raise ValueError("Invalid retention ratio.")

    if earnings_forecasts.empty:
        return None

    earnings_forecasts = earnings_forecasts.sort_values(
        "Year"
    )

    forecast_years = len(earnings_forecasts)

    if earnings_forecasts["Year"].tolist() != list(
        range(1, forecast_years + 1)
    ):
        return None

    current_book = book_equity

    pv_residual_income = 0.0

    records = []

    for _, row in earnings_forecasts.iterrows():

        year = int(row["Year"])

        earnings = float(
            row["Forecast_Earnings"]
        )

        if not np.isfinite(earnings):
            return None

        equity_charge = (
            cost_of_equity * current_book
        )

        residual_income = (
            earnings - equity_charge
        )

        discounted_ri = (
            residual_income
            / (1 + cost_of_equity) ** year
        )

        pv_residual_income += discounted_ri

        retained_income = (
            retention_ratio * earnings
            if earnings > 0
            else earnings
        )

        ending_book = (
            current_book + retained_income
        )

        if ending_book <= 0:
            return None

        records.append({
            "Year": year,
            "Beginning_Book_Equity": current_book,
            "Forecast_Earnings": earnings,
            "Equity_Charge": equity_charge,
            "Residual_Income": residual_income,
            "Discounted_Residual_Income": discounted_ri,
            "Ending_Book_Equity": ending_book,
            "Forecast_ROE": earnings / current_book,
        })

        current_book = ending_book

    terminal_income = (
        records[-1]["Forecast_Earnings"]
        * (1 + terminal_growth)
    )

    terminal_roe = (
        terminal_income / current_book
    )

    if terminal_roe <= 0:
        return None

    terminal_retention = (
        terminal_growth / terminal_roe
    )

    if not 0 <= terminal_retention <= 1:
        return None

    terminal_ri = (
        terminal_income
        - cost_of_equity * current_book
    )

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

    if (
        not np.isfinite(intrinsic_value)
        or intrinsic_value <= 0
    ):
        return None

    return {
        "Intrinsic_Value": intrinsic_value,
        "PV_Residual_Income": pv_residual_income,
        "PV_Terminal_Value": pv_terminal_value,
        "Terminal_ROE": terminal_roe,
        "Terminal_Retention_Ratio": terminal_retention,
        "Cost_of_Equity": cost_of_equity,
        "Terminal_Growth": terminal_growth,
        "Forecasts": pd.DataFrame(records),
    }


# ============================================================
# 4. HISTORICAL FORECAST RELIABILITY
# ============================================================

def estimate_forecast_reliability(
    ticker,
    sector,
    as_of_date,
    held_out_company=False
):

    evaluations = load_forecast_evaluations()

    as_of_date = pd.Timestamp(as_of_date)

    history = evaluations[
        (evaluations["Method"] == "Intelligent_Ensemble")
        & (evaluations["Realization_Date"] < as_of_date)
        & (evaluations["Actual_Filing_Date"] < as_of_date)
        & (evaluations["Horizon_Years"] == 1)
        & (~evaluations["Held_Out_Company"])
    ].copy()

    company_history = history[
        history["Ticker"] == ticker
    ]

    sector_history = history[
        history["Sector"] == sector
    ]

    if (
        not held_out_company
        and len(company_history) >= 5
    ):

        selected = company_history
        source = "Company"

    elif len(sector_history) >= 15:

        selected = sector_history
        source = "Sector"

    elif len(history) >= 30:

        selected = history
        source = "Global"

    else:

        return {
            "Historical_Forecast_SMAPE": np.nan,
            "Reliability_Source": "Insufficient_Evidence",
            "Reliability_Observations": 0,
        }

    return {
        "Historical_Forecast_SMAPE":
            float(selected["SMAPE"].mean()),

        "Reliability_Source": source,

        "Reliability_Observations":
            len(selected),
    }


# ============================================================
# 5. INTEGRATED VALUATION ENGINE
# ============================================================

def generate_adaptive_valuation(
    ticker,
    as_of_date,
    stock_data,
    benchmark_data,
    rate_data,
    equity_risk_premium=DEFAULT_ERP,
    retention_ratio=DEFAULT_RETENTION,
    terminal_growth=DEFAULT_TERMINAL_GROWTH
):

    as_of_date = pd.Timestamp(as_of_date)

    intelligence = generate_intelligent_forecast(
        ticker,
        as_of_date
    )

    if intelligence is None:
        return None

    discount = estimate_adaptive_cost_of_equity(
        stock_data,
        benchmark_data,
        rate_data,
        as_of_date,
        equity_risk_premium=equity_risk_premium
    )

    if discount is None:
        return None

    market = calculate_market_cap(
        ticker,
        as_of_date,
        stock_data
    )

    if market is None:
        return None

    forecasts = intelligence["Forecasts"]

    valuation = adaptive_residual_income_valuation(
        intelligence["Current_Book_Equity"],
        forecasts,
        discount["Cost_of_Equity"],
        retention_ratio=retention_ratio,
        terminal_growth=terminal_growth
    )

    if valuation is None:
        return None

    market_cap = float(market["Market_Cap"])

    if not np.isfinite(market_cap) or market_cap <= 0:
        return None

    intrinsic_value = valuation["Intrinsic_Value"]

    reliability = estimate_forecast_reliability(
        ticker,
        intelligence["Sector"],
        as_of_date,
        intelligence["Held_Out_Company"]
    )

    year_one = forecasts.iloc[0]

    year_five = forecasts.iloc[-1]

    return {
        "Ticker": ticker,
        "Sector": intelligence["Sector"],
        "Observation_Date": as_of_date,

        "Book_Equity":
            intelligence["Current_Book_Equity"],

        "TTM_Net_Income":
            intelligence["Current_TTM_Income"],

        "Historical_ROE":
            intelligence["Current_ROE"],

        "Market_Cap": market_cap,

        "Intrinsic_Value": intrinsic_value,

        "Valuation_Gap":
            intrinsic_value / market_cap - 1,

        "Valuation_Gap_Pct":
            100 * (intrinsic_value / market_cap - 1),

        "Forecast_Earnings_1Y":
            year_one["Forecast_Earnings"],

        "Forecast_Earnings_5Y":
            year_five["Forecast_Earnings"],

        "Forecast_Dispersion_1Y":
            year_one["Forecast_Dispersion"],

        "Forecast_Dispersion_5Y":
            year_five["Forecast_Dispersion"],

        "Forecast_Method": "Intelligent_Ensemble",

        "Selected_Model_1Y":
            year_one["Selected_Model"],

        "Selection_Source_1Y":
            year_one["Selection_Source"],

        "Selection_Source_5Y":
            year_five["Selection_Source"],

        "Persistence_Fallback_Years":
            int(
                (
                    forecasts["Selection_Source"]
                    == "Persistence_Fallback"
                ).sum()
            ),

        "Raw_Beta": discount["Raw_Beta"],

        "Adjusted_Beta": discount["Adjusted_Beta"],

        "Cost_of_Equity":
            valuation["Cost_of_Equity"],

        "Terminal_Growth":
            valuation["Terminal_Growth"],

        "Terminal_ROE":
            valuation["Terminal_ROE"],

        "Terminal_Retention_Ratio":
            valuation["Terminal_Retention_Ratio"],

        "PV_Residual_Income":
            valuation["PV_Residual_Income"],

        "PV_Terminal_Value":
            valuation["PV_Terminal_Value"],

        "Terminal_Value_Share":
            valuation["PV_Terminal_Value"]
            / intrinsic_value,

        "Income_Filing_Date":
            intelligence["Income_Filing_Date"],

        "Equity_Filing_Date":
            intelligence["Equity_Filing_Date"],

        "Shares_Filing_Date":
            market["Shares_Filing_Date"],

        "Price_Date": market["Price_Date"],

        "Beta_Window_End":
            discount["Beta_Window_End"],

        "Risk_Free_Rate_Date":
            discount["Risk_Free_Rate_Date"],

        **reliability,
    }


# ============================================================
# 6. INTEGRATION VALIDATION
# ============================================================

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    tickers = [
        "AAPL", "MSFT", "AMZN",
        "JPM", "WMT", "PG",
        "KO", "CVX", "NVDA",
    ]

    dates = [
        "2020-01-01",
        "2023-01-01",
        "2025-01-01",
    ]

    benchmark = fetch_market_history(
        "SPY",
        start="2015-01-01",
        end="2026-01-01"
    )

    rates = fetch_risk_free_rates()

    results = []
    unavailable = []

    for ticker in tickers:

        print(f"Processing {ticker}...")

        stock = fetch_market_history(
            ticker,
            start="2015-01-01",
            end="2026-01-01"
        )

        for date in dates:

            result = generate_adaptive_valuation(
                ticker,
                date,
                stock,
                benchmark,
                rates
            )

            if result is None:

                unavailable.append({
                    "Ticker": ticker,
                    "Observation_Date": date,
                })

                continue

            results.append(result)

    if not results:
        raise RuntimeError(
            "No integrated valuations generated."
        )

    df = pd.DataFrame(results)

    columns = [
        "Ticker",
        "Observation_Date",
        "Market_Cap",
        "Intrinsic_Value",
        "Valuation_Gap_Pct",
        "Cost_of_Equity",
        "Selected_Model_1Y",
        "Selection_Source_1Y",
        "Selection_Source_5Y",
        "Historical_Forecast_SMAPE",
    ]

    print("\nINTEGRATED ADAPTIVE VALUATIONS\n")

    print(
        df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nVALUATION GAP SUMMARY")

    print(
        df.groupby("Ticker")["Valuation_Gap_Pct"]
        .agg(["mean", "min", "max"])
        .round(4)
        .to_string()
    )

    print("\nFORECAST SELECTION SOURCES")

    print(df["Selection_Source_1Y"].value_counts())

    print("\nUNAVAILABLE VALUATIONS")

    if unavailable:
        print(
            pd.DataFrame(unavailable)
            .to_string(index=False)
        )
    else:
        print("None")

    for column in [
        "Income_Filing_Date",
        "Equity_Filing_Date",
        "Shares_Filing_Date",
        "Price_Date",
        "Beta_Window_End",
        "Risk_Free_Rate_Date",
    ]:

        assert (
            df[column] < df["Observation_Date"]
        ).all(), f"Date violation: {column}"

    assert (
        df["Cost_of_Equity"]
        > df["Terminal_Growth"]
    ).all()

    assert df[
        "Terminal_Retention_Ratio"
    ].between(0, 1).all()

    assert (
        df["Intrinsic_Value"] > 0
    ).all()

    assert np.isfinite(
        df["Intrinsic_Value"]
    ).all()

    df.to_csv(
        OUTPUT_DIR / "v2_integrated_valuations.csv",
        index=False
    )

    pd.DataFrame(
        unavailable,
        columns=["Ticker", "Observation_Date"]
    ).to_csv(
        OUTPUT_DIR / "v2_unavailable_valuations.csv",
        index=False
    )

    print("\nTotal successful valuations:", len(df))

    print("Unavailable valuations:", len(unavailable))

    print("\nIntegrated valuation validation passed.")