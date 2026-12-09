"""
IntrinsicIQ V2 - Integrated Predictive Evaluation
ISE 537 Final Project

Compares conventional financial predictors, V1 valuation
signals and V2 adaptive valuation intelligence using
identical historical observations.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.exceptions import ConvergenceWarning

from src.data.market_history import fetch_market_history
from src.data.risk_free_rate import fetch_risk_free_rates

from src.intelligence.adaptive_valuation import (
    generate_adaptive_valuation,
    generate_intelligent_forecast,
    estimate_forecast_reliability,
)

from src.data.cost_of_equity import (
    estimate_adaptive_cost_of_equity,
)

from sklearn.impute import SimpleImputer

from src.intelligence.feature_engineering import (
    MARKET_FEATURES,
    FUNDAMENTAL_OLS_FEATURES,
    LASSO_FEATURES,
    TARGET,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

TEST_START = pd.Timestamp("2022-01-01")
TEST_END = pd.Timestamp("2025-11-01")

EXCLUDED_TICKERS = ["XOM"]

V2_FEATURES = [
    "Adaptive_Valuation_Gap",
    "Adaptive_Cost_of_Equity",
    "Forecast_Earnings_Change_1Y",
    "Forecast_Earnings_Change_5Y",
    "Forecast_Disagreement_1Y",
    "Forecast_Disagreement_5Y",
    "Forecast_Historical_Error",
]

MODEL_CONFIG = {
    "M0_Historical_Mean": [],

    "M1_Market_OLS":
        MARKET_FEATURES,

    "M2_Fundamental_OLS":
        FUNDAMENTAL_OLS_FEATURES,

    "M4_Fundamental_LASSO":
        FUNDAMENTAL_OLS_FEATURES,

    "M5_IntrinsicIQ_V1_LASSO":
        LASSO_FEATURES,

    "M6_IntrinsicIQ_V2_LASSO":
        LASSO_FEATURES + V2_FEATURES + [
            "V2_Valuation_Available",
            "V2_Forecast_Available",
        ],
}

ALPHA_GRID = np.logspace(-6, -1, 26)


# ============================================================
# 1. INTEGRATE V2 VALUATION FEATURES
# ============================================================

def build_integrated_dataset():

    baseline = pd.read_csv(
        OUTPUT_DIR / "expanded_research_dataset.csv",
        parse_dates=[
            "Observation_Date",
            "Entry_Date",
            "Exit_Date",
            "Income_Filing_Date",
            "Equity_Filing_Date",
            "Shares_Filing_Date",
            "Price_Date",
        ]
    )

    baseline = baseline[
        ~baseline["Ticker"].isin(EXCLUDED_TICKERS)
    ].copy()

    benchmark = fetch_market_history(
        "SPY",
        start="2015-01-01",
        end="2026-01-01"
    )

    rates = fetch_risk_free_rates()

    records = []
    coverage = []

    for ticker, company in baseline.groupby("Ticker"):

        print(f"\nIntegrating {ticker}...")

        stock = fetch_market_history(
            ticker,
            start="2015-01-01",
            end="2026-01-01"
        )

        successful = 0

        for _, row in company.iterrows():

            date = row["Observation_Date"]

            valuation = generate_adaptive_valuation(
                ticker,
                date,
                stock,
                benchmark,
                rates
            )


            intelligence = generate_intelligent_forecast(
                ticker, date
            )

            features = {
                feature: np.nan
                for feature in V2_FEATURES
            }

            features.update({
                "V2_Intrinsic_Value": np.nan,
                "V2_Income_Filing_Date": pd.NaT,
                "V2_Equity_Filing_Date": pd.NaT,
                "V2_Shares_Filing_Date": pd.NaT,
                "V2_Price_Date": pd.NaT,
                "V2_Beta_Window_End": pd.NaT,
                "V2_Risk_Free_Rate_Date": pd.NaT,
                "V2_Selection_Source": "Unavailable",
                "V2_Reliability_Source": "Unavailable",
                "V2_Fallback_Years": np.nan,
                "V2_Valuation_Available": 0,
                "V2_Forecast_Available": 0,
            })

            market_cap = float(row["Market_Cap"])

            if intelligence is not None:

                forecasts = intelligence["Forecasts"]

                current_income = intelligence[
                    "Current_TTM_Income"
                ]

                first = forecasts.iloc[0]
                last = forecasts.iloc[-1]

                reliability = estimate_forecast_reliability(
                    ticker,
                    intelligence["Sector"],
                    date,
                    intelligence["Held_Out_Company"]
                )

                features.update({
                    "Forecast_Earnings_Change_1Y":
                        (
                            first["Forecast_Earnings"]
                            - current_income
                        ) / market_cap,

                    "Forecast_Earnings_Change_5Y":
                        (
                            last["Forecast_Earnings"]
                            - current_income
                        ) / market_cap,

                    "Forecast_Disagreement_1Y":
                        first["Forecast_Dispersion"]
                        / market_cap,

                    "Forecast_Disagreement_5Y":
                        last["Forecast_Dispersion"]
                        / market_cap,

                    "Forecast_Historical_Error":
                        reliability[
                            "Historical_Forecast_SMAPE"
                        ] / 100,

                    "V2_Income_Filing_Date":
                        intelligence["Income_Filing_Date"],

                    "V2_Equity_Filing_Date":
                        intelligence["Equity_Filing_Date"],

                    "V2_Selection_Source":
                        first["Selection_Source"],

                    "V2_Reliability_Source":
                        reliability["Reliability_Source"],

                    "V2_Fallback_Years":
                        int(
                            (
                                forecasts["Selection_Source"]
                                == "Equal_Weight_Fallback"
                            ).sum()
                        ),

                    "V2_Forecast_Available": 1,
                })

            if valuation is not None:

                features.update({
                    "Adaptive_Valuation_Gap":
                        valuation["Valuation_Gap"],

                    "Adaptive_Cost_of_Equity":
                        valuation["Cost_of_Equity"],

                    "V2_Intrinsic_Value":
                        valuation["Intrinsic_Value"],

                    "V2_Shares_Filing_Date":
                        valuation["Shares_Filing_Date"],

                    "V2_Price_Date":
                        valuation["Price_Date"],

                    "V2_Beta_Window_End":
                        valuation["Beta_Window_End"],

                    "V2_Risk_Free_Rate_Date":
                        valuation["Risk_Free_Rate_Date"],

                    "V2_Valuation_Available": 1,
                })

            else:

                discount = estimate_adaptive_cost_of_equity(
                    stock,
                    benchmark,
                    rates,
                    date
                )

                if discount is not None:

                    features.update({
                        "Adaptive_Cost_of_Equity":
                            discount["Cost_of_Equity"],

                        "V2_Beta_Window_End":
                            discount["Beta_Window_End"],

                        "V2_Risk_Free_Rate_Date":
                            discount["Risk_Free_Rate_Date"],
                    })

            record = row.to_dict()
            record.update(features)

            records.append(record)

            successful += 1

        coverage.append({
            "Ticker": ticker,
            "Baseline_Observations": len(company),
            "Integrated_Observations": successful,
            "Coverage_Pct":
                100 * successful / len(company),
        })

        print(
            f"Integrated observations: "
            f"{successful}/{len(company)}"
        )

    if not records:
        raise RuntimeError(
            "No integrated observations generated."
        )

    dataset = pd.DataFrame(records)

    dataset = dataset.sort_values(
        ["Observation_Date", "Ticker"]
    ).reset_index(drop=True)

    return dataset, pd.DataFrame(coverage)


# ============================================================
# 2. VALIDATE MATCHED DATASET
# ============================================================

def validate_dataset(dataset):

    assert not dataset.duplicated([
        "Ticker", "Observation_Date"
    ]).any()

    date_columns = [
        "V2_Income_Filing_Date",
        "V2_Equity_Filing_Date",
        "V2_Shares_Filing_Date",
        "V2_Price_Date",
        "V2_Beta_Window_End",
        "V2_Risk_Free_Rate_Date",
    ]

    for column in date_columns:

        available = dataset[column].notna()

        assert (
            dataset.loc[available, column]
            < dataset.loc[available, "Observation_Date"]
        ).all(), f"Date violation: {column}"

    assert (
        dataset["Entry_Date"]
        >= dataset["Observation_Date"]
    ).all()

    assert (
        dataset["Exit_Date"]
        > dataset["Entry_Date"]
    ).all()

    required = list(set(
        LASSO_FEATURES + [TARGET]
    ))

    assert not np.isinf(
        dataset[V2_FEATURES].to_numpy(dtype=float)
    ).any()

    assert np.isfinite(
        dataset[required].to_numpy(dtype=float)
    ).all()

    print("\nIntegrated dataset validation passed.")


# ============================================================
# 3. MODEL TRAINING
# ============================================================

def fit_model(training, name, alpha=0.001):

    features = MODEL_CONFIG[name]

    if name == "M0_Historical_Mean":
        return float(training[TARGET].mean())

    if name.endswith("_OLS"):

        estimator = LinearRegression()

    else:

        estimator = Lasso(
            alpha=alpha,
            max_iter=100000,
            tol=1e-6
        )

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True
            )
        ),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])

    with warnings.catch_warnings():

        warnings.simplefilter(
            "error", ConvergenceWarning
        )

        model.fit(
            training[features],
            training[TARGET]
        )

    return model


def predict(model, data, name):

    if name == "M0_Historical_Mean":

        return np.full(
            len(data),
            model
        )

    return model.predict(
        data[MODEL_CONFIG[name]]
    )


# ============================================================
# 4. CHRONOLOGICAL PARAMETER SELECTION
# ============================================================

def optimize_parameters(dataset):

    parameters = {}
    details = []

    development = dataset[
        (dataset["Observation_Date"] < TEST_START)
        & (dataset["Exit_Date"] < TEST_START)
    ].copy()

    folds = []

    for year in [2018, 2019, 2020, 2021]:

        start = pd.Timestamp(f"{year}-01-01")
        end = pd.Timestamp(f"{year + 1}-01-01")

        training = development[
            (development["Observation_Date"] < start)
            & (development["Exit_Date"] < start)
        ]

        validation = development[
            (development["Observation_Date"] >= start)
            & (development["Observation_Date"] < end)
            & (development["Exit_Date"] < end)
        ]

        if len(training) >= 50 and len(validation) >= 20:

            folds.append((
                year,
                training,
                validation
            ))

    if len(folds) < 2:

        raise RuntimeError(
            "Insufficient chronological validation folds."
        )

    print("\nPARAMETER SELECTION FOLDS")

    for year, training, validation in folds:

        print(
            year,
            "| Training:", len(training),
            "| Validation:", len(validation)
        )

    for name in MODEL_CONFIG:

        if not name.endswith("_LASSO"):
            continue

        candidates = []

        for alpha in ALPHA_GRID:

            errors = []
            converged = True

            for year, training, validation in folds:

                try:

                    model = fit_model(
                        training,
                        name,
                        alpha=float(alpha)
                    )

                    predictions = predict(
                        model,
                        validation,
                        name
                    )

                    rmse = np.sqrt(
                        np.mean(
                            (
                                validation[TARGET].to_numpy()
                                - predictions
                            ) ** 2
                        )
                    )

                    errors.append(rmse)

                except ConvergenceWarning:

                    converged = False
                    break

            mean_rmse = (
                float(np.mean(errors))
                if converged
                else np.nan
            )

            details.append({
                "Model": name,
                "Alpha": float(alpha),
                "Mean_Validation_RMSE": mean_rmse,
                "Converged": converged,
                "Completed_Folds": len(errors),
            })

            if converged:

                candidates.append((
                    mean_rmse,
                    -float(alpha),
                    float(alpha)
                ))

        if not candidates:

            raise RuntimeError(
                f"No converged parameters for {name}"
            )

        best = min(candidates)

        parameters[name] = best[2]

        print(
            name,
            "| Alpha:", best[2],
            "| Validation RMSE:", best[0]
        )

    pd.DataFrame(details).to_csv(
        OUTPUT_DIR / "v2_parameter_selection.csv",
        index=False
    )

    return parameters


# ============================================================
# 5. WALK-FORWARD EVALUATION
# ============================================================

def walk_forward(dataset, parameters):

    dates = sorted(
        dataset.loc[
            dataset["Observation_Date"].between(
                TEST_START,
                TEST_END
            ),
            "Observation_Date"
        ].unique()
    )

    results = []

    for date in dates:

        date = pd.Timestamp(date)

        training = dataset[
            (dataset["Observation_Date"] < date)
            & (dataset["Exit_Date"] < date)
        ]

        testing = dataset[
            dataset["Observation_Date"] == date
        ]

        if len(training) < 50 or testing.empty:
            continue

        assert training["Exit_Date"].max() < date

        print(
            f"Forecasting {date:%Y-%m}"
            f" | Training: {len(training)}"
            f" | Testing: {len(testing)}"
        )

        for name in MODEL_CONFIG:

            model = fit_model(
                training,
                name,
                alpha=parameters.get(name, 0.001)
            )

            predictions = predict(
                model,
                testing,
                name
            )

            output = testing[[
                "Ticker",
                "Observation_Date",
                "Entry_Date",
                "Exit_Date",
                TARGET,
            ]].copy()

            output["Model"] = name

            output["Predicted_Return"] = predictions

            output["Training_Observations"] = len(
                training
            )

            output["Latest_Training_Exit_Date"] = (
                training["Exit_Date"].max()
            )

            results.append(output)

    if not results:

        raise RuntimeError(
            "No walk-forward predictions generated."
        )

    predictions = pd.concat(
        results,
        ignore_index=True
    )

    assert not predictions.duplicated([
        "Ticker",
        "Observation_Date",
        "Model",
    ]).any()

    assert (
        predictions["Latest_Training_Exit_Date"]
        < predictions["Observation_Date"]
    ).all()

    assert np.isfinite(
        predictions["Predicted_Return"]
    ).all()

    assert (
        predictions.groupby("Model")
        .size()
        .nunique()
        == 1
    )

    return predictions


# ============================================================
# 6. COMPARATIVE PERFORMANCE
# ============================================================

def evaluate_predictions(predictions):

    benchmark = predictions[
        predictions["Model"]
        == "M0_Historical_Mean"
    ][[
        "Ticker",
        "Observation_Date",
        "Predicted_Return",
    ]].rename(columns={
        "Predicted_Return": "Benchmark_Return"
    })

    results = []

    for name, group in predictions.groupby("Model"):

        comparison = group.merge(
            benchmark,
            on=["Ticker", "Observation_Date"],
            validate="one_to_one"
        )

        assert len(comparison) == len(benchmark)

        actual = comparison[TARGET].to_numpy()

        predicted = comparison[
            "Predicted_Return"
        ].to_numpy()

        baseline = comparison[
            "Benchmark_Return"
        ].to_numpy()

        errors = actual - predicted

        mse = np.mean(errors ** 2)

        benchmark_sse = np.sum(
            (actual - baseline) ** 2
        )

        rank_ic = []

        for _, month in comparison.groupby(
            "Observation_Date"
        ):

            if (
                len(month) >= 3
                and month["Predicted_Return"].nunique() > 1
                and month[TARGET].nunique() > 1
            ):

                rank_ic.append(
                    month["Predicted_Return"].corr(
                        month[TARGET],
                        method="spearman"
                    )
                )

        results.append({
            "Model": name,

            "Observations": len(comparison),

            "RMSE": np.sqrt(mse),

            "MAE": np.mean(np.abs(errors)),

            "Directional_Accuracy":
                np.mean(
                    np.sign(actual)
                    == np.sign(predicted)
                ),

            "Out_of_Sample_R2":
                (
                    1 - np.sum(errors ** 2)
                    / benchmark_sse
                )
                if benchmark_sse > 0
                else np.nan,

            "Mean_Rank_IC":
                np.mean(rank_ic)
                if rank_ic
                else np.nan,

            "Rank_IC_Months": len(rank_ic),

            "Predicted_Positive_Pct":
                100 * np.mean(predicted > 0),
        })

    return pd.DataFrame(results)


# ============================================================
# 7. EXECUTE COMPLETE EXPERIMENT
# ============================================================

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset, coverage = build_integrated_dataset()

    validate_dataset(dataset)

    dataset.to_csv(
        OUTPUT_DIR / "v2_research_dataset.csv",
        index=False
    )

    coverage.to_csv(
        OUTPUT_DIR / "v2_predictive_coverage.csv",
        index=False
    )

    print("\nINTEGRATED DATASET COVERAGE")

    print(
        coverage.round(2).to_string(index=False)
    )

    print("\nTotal observations:", len(dataset))

    print(
        "Companies:",
        dataset["Ticker"].nunique()
    )

    print("\nDate range:")
    print(dataset["Observation_Date"].min())
    print(dataset["Observation_Date"].max())

    print("\nV2 FEATURE SUMMARY")

    print(
        dataset[V2_FEATURES]
        .describe()
        .round(4)
        .to_string()
    )

    parameters = optimize_parameters(dataset)

    predictions = walk_forward(
        dataset,
        parameters
    )

    performance = evaluate_predictions(
        predictions
    )

    predictions.to_csv(
        OUTPUT_DIR / "v2_walk_forward_predictions.csv",
        index=False
    )

    performance.to_csv(
        OUTPUT_DIR / "v2_predictive_performance.csv",
        index=False
    )

    pd.DataFrame([
        {"Model": name, "Alpha": alpha}
        for name, alpha in parameters.items()
    ]).to_csv(
        OUTPUT_DIR / "v2_optimal_parameters.csv",
        index=False
    )

    print("\nMATCHED OUT-OF-SAMPLE PERFORMANCE")

    print(
        performance.round(6).to_string(index=False)
    )

    print("\nTotal forecasts:", len(predictions))

    print(
        "Forecast months:",
        predictions["Observation_Date"].nunique()
    )

    print("\nV2 predictive evaluation completed.")