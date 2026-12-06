"""
IntrinsicIQ - Feature Engineering Engine
ISE 537 Final Project

Constructs historical market and fundamental features
for equity return prediction.
"""

import numpy as np
import pandas as pd

from src.data.market_history import fetch_market_history

from src.intelligence.valuation_signals import (
    generate_valuation_signal,
    residual_income_valuation,
)

from src.intelligence.valuation_sensitivity import SCENARIOS


# ============================================================
# 1. FEATURE DEFINITIONS
# ============================================================

MARKET_FEATURES = [
    "Momentum_1M",
    "Momentum_3M",
    "Momentum_6M",
    "Volatility_3M",
]

FUNDAMENTAL_FEATURES = [
    "ROE",
    "Earnings_Yield",
    "Book_to_Market",
    "Residual_Income_Yield",
]

VALUATION_FEATURES = [
    "Valuation_Gap",
    "Valuation_Dispersion",
]

ALL_FEATURES = (
    MARKET_FEATURES
    + FUNDAMENTAL_FEATURES
    + VALUATION_FEATURES
)

TARGET = "Forward_Return_1M"


# ============================================================
# 2. REGRESSION FEATURE CONFIGURATION
# ============================================================

# Residual Income Yield is excluded from regression because
# it is an exact linear combination of Earnings Yield
# and Book-to-Market at a fixed cost of equity.
# It remains available in the original dataset.

REGRESSION_FUNDAMENTAL_FEATURES = [
    "ROE",
    "Earnings_Yield",
    "Book_to_Market",
]

REGRESSION_FEATURES = (
    MARKET_FEATURES
    + REGRESSION_FUNDAMENTAL_FEATURES
    + VALUATION_FEATURES
)


# ============================================================
# 3. MODEL-SPECIFIC FEATURE CONFIGURATIONS
# ============================================================

MARKET_OLS_FEATURES = MARKET_FEATURES.copy()

FUNDAMENTAL_OLS_FEATURES = (
    MARKET_FEATURES
    + REGRESSION_FUNDAMENTAL_FEATURES
)

# Retained for supplementary multicollinearity diagnostics.
INTRINSICIQ_OLS_FEATURES = (
    FUNDAMENTAL_OLS_FEATURES
    + ["Valuation_Gap"]
)

# Replace Book-to-Market with Valuation Gap to address
# severe multicollinearity in the valuation-based OLS model.
VALUATION_REPLACEMENT_FEATURES = (
    MARKET_FEATURES
    + [
        "ROE",
        "Earnings_Yield",
        "Valuation_Gap",
    ]
)

LASSO_FEATURES = REGRESSION_FEATURES.copy()

FUNDAMENTAL_LASSO_FEATURES = (
    FUNDAMENTAL_OLS_FEATURES.copy()
)

MODEL_FEATURES = {
    "M1_Market_OLS": MARKET_OLS_FEATURES,

    "M2_Fundamental_OLS": FUNDAMENTAL_OLS_FEATURES,

    "M3_Valuation_Replacement_OLS":
        VALUATION_REPLACEMENT_FEATURES,

    "M4_Fundamental_LASSO":
        FUNDAMENTAL_LASSO_FEATURES,

    "M5_IntrinsicIQ_LASSO": LASSO_FEATURES,
}


# ============================================================
# 4. MARKET FEATURE ENGINEERING
# ============================================================

def calculate_market_features(market_data, as_of_date):

    as_of_date = pd.Timestamp(as_of_date)

    history = (
        market_data[
            market_data["Date"] < as_of_date
        ]
        .sort_values("Date")
        .copy()
    )

    if len(history) < 127:
        return None

    prices = history["Adj Close"]
    returns = prices.pct_change()

    features = {
        "Momentum_1M": (
            prices.iloc[-1] / prices.iloc[-22] - 1
        ),

        "Momentum_3M": (
            prices.iloc[-1] / prices.iloc[-64] - 1
        ),

        "Momentum_6M": (
            prices.iloc[-1] / prices.iloc[-127] - 1
        ),

        "Volatility_3M": (
            returns.tail(63).std() * np.sqrt(252)
        ),
    }

    return features


# ============================================================
# 5. FUNDAMENTAL FEATURE ENGINEERING
# ============================================================

def calculate_fundamental_features(signal):

    market_cap = signal["Market_Cap"]
    book_equity = signal["Book_Equity"]
    net_income = signal["TTM_Net_Income"]
    cost_of_equity = signal["Cost_of_Equity"]

    if market_cap <= 0 or book_equity <= 0:
        return None

    residual_income = (
        net_income - cost_of_equity * book_equity
    )

    return {
        "ROE": net_income / book_equity,

        "Earnings_Yield": net_income / market_cap,

        "Book_to_Market": book_equity / market_cap,

        "Residual_Income_Yield": (
            residual_income / market_cap
        ),

        "Valuation_Gap": signal["Valuation_Gap"],
    }


# ============================================================
# 6. VALUATION DISPERSION
# ============================================================

def calculate_valuation_dispersion(signal):

    valuations = []

    for parameters in SCENARIOS.values():

        result = residual_income_valuation(
            book_equity=signal["Book_Equity"],
            net_income=signal["TTM_Net_Income"],
            **parameters
        )

        if result is not None:
            valuations.append(result["Intrinsic_Value"])

    if len(valuations) != len(SCENARIOS):
        return np.nan

    return (
        max(valuations) - min(valuations)
    ) / signal["Market_Cap"]


# ============================================================
# 7. TARGET VARIABLE CONSTRUCTION
# ============================================================

def calculate_forward_return(
    market_data,
    as_of_date
):

    as_of_date = pd.Timestamp(as_of_date)

    next_month = (
        as_of_date + pd.DateOffset(months=1)
    )

    # Enter at the first trading day's close
    # on or after the observation date.
    entry = market_data[
        market_data["Date"] >= as_of_date
    ].sort_values("Date")

    # Exit at the first trading day's close
    # on or after the next monthly observation.
    exit_data = market_data[
        market_data["Date"] >= next_month
    ].sort_values("Date")

    if entry.empty or exit_data.empty:
        return None

    entry_row = entry.iloc[0]
    exit_row = exit_data.iloc[0]

    if exit_row["Date"] <= entry_row["Date"]:
        return None

    forward_return = (
        exit_row["Adj Close"]
        / entry_row["Adj Close"]
        - 1
    )

    return {
        "Entry_Date": entry_row["Date"],
        "Exit_Date": exit_row["Date"],
        "Forward_Return_1M": forward_return,
    }


# ============================================================
# 8. BUILD INDIVIDUAL FEATURE OBSERVATIONS
# ============================================================

def build_feature_row(
    ticker,
    as_of_date,
    market_data
):

    market_features = calculate_market_features(
        market_data,
        as_of_date
    )

    if market_features is None:
        return None

    signal = generate_valuation_signal(
        ticker,
        as_of_date,
        market_data
    )

    if signal is None:
        return None

    fundamental_features = (
        calculate_fundamental_features(signal)
    )

    if fundamental_features is None:
        return None

    dispersion = calculate_valuation_dispersion(
        signal
    )

    target = calculate_forward_return(
        market_data,
        as_of_date
    )

    if target is None:
        return None

    return {
        "Ticker": ticker,
        "Observation_Date": pd.Timestamp(as_of_date),

        **market_features,
        **fundamental_features,

        "Valuation_Dispersion": dispersion,

        **target,

        "Market_Cap": signal["Market_Cap"],
        "Intrinsic_Value": signal["Intrinsic_Value"],

        "Equity_Filing_Date": (
            signal["Equity_Filing_Date"]
        ),

        "Shares_Filing_Date": (
            signal["Shares_Filing_Date"]
        ),

        "Price_Date": signal["Price_Date"],

        "Book_Equity": signal["Book_Equity"],
        "TTM_Net_Income": signal["TTM_Net_Income"],

        "Equity_Period_End": signal["Equity_Period_End"],
        "Equity_Method": signal["Equity_Method"],

        "Income_Period_End": signal["Income_Period_End"],
        "Income_Filing_Date": signal["Income_Filing_Date"],
        "Income_Method": signal["Income_Method"],
    }


# ============================================================
# 9. BUILD COMPANY-LEVEL DATASET
# ============================================================

def build_company_dataset(
    ticker,
    market_data,
    start="2016-01-01",
    end="2025-11-01"
):

    dates = pd.date_range(
        start=start,
        end=end,
        freq="MS"
    )

    rows = []

    for date in dates:

        row = build_feature_row(
            ticker,
            date,
            market_data
        )

        if row is not None:
            rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 10. MODULE TESTING AND VALIDATION
# ============================================================

if __name__ == "__main__":

    ticker = "AAPL"

    market_data = fetch_market_history(
        ticker,
        start="2015-01-01",
        end="2026-12-06"
    )

    df = build_company_dataset(
        ticker,
        market_data
    )

    if df.empty:
        raise RuntimeError(
            "No feature observations generated."
        )

    print("\nFEATURE DATASET\n")
    print(df.head().to_string(index=False))

    print("\nDataset dimensions:")
    print(df.shape)

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nFeature summary:")
    print(
        df[ALL_FEATURES + [TARGET]]
        .describe()
        .round(4)
        .to_string()
    )

    # Validate historical information availability.
    assert (
        df["Equity_Filing_Date"]
        < df["Observation_Date"]
    ).all()

    assert (
        df["Shares_Filing_Date"]
        < df["Observation_Date"]
    ).all()

    assert (
        df["Price_Date"]
        < df["Observation_Date"]
    ).all()

    # Validate target construction.
    assert (
        df["Entry_Date"]
        >= df["Observation_Date"]
    ).all()

    assert (
        df["Exit_Date"] > df["Entry_Date"]
    ).all()

    # Validate observation uniqueness.
    assert not df.duplicated(
        ["Ticker", "Observation_Date"]
    ).any()

    print("\nFeature date validation passed.")

    print("\nFEATURE CONFIGURATION")
    print("Stored features:", len(ALL_FEATURES))
    print("Regression features:", len(REGRESSION_FEATURES))

    print("\nMODEL CONFIGURATIONS")

    for name, features in MODEL_FEATURES.items():
        print(f"{name}: {len(features)} features")