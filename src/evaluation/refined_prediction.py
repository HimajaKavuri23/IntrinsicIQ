"""
IntrinsicIQ - Refined Predictive Intelligence
ISE 537 Final Project

Matched OLS and LASSO evaluation of conventional
and residual-income valuation signals.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Lasso

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results"

TEST_START = pd.Timestamp("2022-01-01")
TEST_END = pd.Timestamp("2025-11-01")

TARGET = "Forward_Return_1M"

ALPHAS = np.logspace(-5, -1, 13)

MARKET = [
    "Momentum_1M",
    "Momentum_3M",
    "Momentum_6M",
    "Volatility_3M",
]

FUNDAMENTAL = MARKET + [
    "ROE",
    "Earnings_Yield",
    "Book_to_Market",
]

V1 = [
    "Valuation_Gap",
    "Valuation_Dispersion",
]

V2 = [
    "Adaptive_Valuation_Gap",
    "Adaptive_Cost_of_Equity",
    "Forecast_Earnings_Change_1Y",
    "Forecast_Earnings_Change_5Y",
    "Forecast_Disagreement_1Y",
    "Forecast_Disagreement_5Y",
    "Forecast_Historical_Error",
]


class Winsorizer(BaseEstimator, TransformerMixin):

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):

        X = np.asarray(X, dtype=float)

        self.lower_bounds_ = np.quantile(
            X, self.lower, axis=0
        )

        self.upper_bounds_ = np.quantile(
            X, self.upper, axis=0
        )

        return self

    def transform(self, X):

        return np.clip(
            np.asarray(X, dtype=float),
            self.lower_bounds_,
            self.upper_bounds_
        )


def load_dataset():

    df = pd.read_csv(
        OUTPUT / "v2_research_dataset.csv",
        parse_dates=[
            "Observation_Date",
            "Entry_Date",
            "Exit_Date",
        ]
    )

    assert not df.duplicated(
        ["Ticker", "Observation_Date"]
    ).any()

    assert (
        df["Exit_Date"] > df["Entry_Date"]
    ).all()

    # Cross-sectional features use only information
    # available at the same observation date.

    for feature in FUNDAMENTAL + V1 + V2:

        df[f"Rank_{feature}"] = (
            df.groupby("Observation_Date")[feature]
            .rank(pct=True)
            - 0.5
        )

    return df.sort_values(
        ["Observation_Date", "Ticker"]
    ).reset_index(drop=True)


MODELS = {
    "M0_Historical_Mean": [],

    "M1_Market_OLS": MARKET,

    "M2_Fundamental_OLS": FUNDAMENTAL,

    "M3_Valuation_OLS":
        FUNDAMENTAL + ["Valuation_Gap"],

    "M4_Fundamental_LASSO":
        FUNDAMENTAL,

    "M5_V1_LASSO":
        FUNDAMENTAL + V1,

    "M6_V2_LASSO":
        FUNDAMENTAL + V2,

    "M7_Ranked_Fundamental_LASSO":
        [f"Rank_{x}" for x in FUNDAMENTAL],

    "M8_Ranked_V1_LASSO":
        [f"Rank_{x}" for x in FUNDAMENTAL + V1],

    "M9_Ranked_V2_LASSO":
        [f"Rank_{x}" for x in FUNDAMENTAL + V2],

    "M10_Adaptive_Valuation_OLS":
        FUNDAMENTAL + ["Adaptive_Valuation_Gap"],
}


def fit_model(train, name, alpha=0.001):

    if name == "M0_Historical_Mean":
        return train[TARGET].mean()

    if name.endswith("_OLS"):

        estimator = LinearRegression()

    else:

        estimator = Lasso(
            alpha=alpha,
            max_iter=100000,
            tol=1e-6
        )

    pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        ("winsorizer", Winsorizer()),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])

    pipeline.fit(
        train[MODELS[name]],
        train[TARGET]
    )

    return pipeline


def predict(model, test, name):

    if name == "M0_Historical_Mean":
        return np.full(len(test), model)

    return model.predict(test[MODELS[name]])


def select_parameters(df):

    development = df[
        (df["Observation_Date"] < TEST_START)
        & (df["Exit_Date"] < TEST_START)
    ]

    folds = []

    for year in [2018, 2019, 2020, 2021]:

        start = pd.Timestamp(f"{year}-01-01")
        end = pd.Timestamp(f"{year+1}-01-01")

        train = development[
            (development["Observation_Date"] < start)
            & (development["Exit_Date"] < start)
        ]

        valid = development[
            (development["Observation_Date"] >= start)
            & (development["Observation_Date"] < end)
            & (development["Exit_Date"] < end)
        ]

        if len(train) >= 50 and len(valid) >= 20:
            folds.append((train, valid))

    assert len(folds) >= 2

    parameters = {}
    records = []

    for name in MODELS:

        if not name.endswith("_LASSO"):
            continue

        candidates = []

        for alpha in ALPHAS:

            errors = []

            for train, valid in folds:

                model = fit_model(
                    train, name, float(alpha)
                )

                predicted = predict(
                    model, valid, name
                )

                rmse = np.sqrt(np.mean(
                    (valid[TARGET] - predicted) ** 2
                ))

                errors.append(rmse)

            score = float(np.mean(errors))

            candidates.append(
                (score, -float(alpha), float(alpha))
            )

            records.append({
                "Model": name,
                "Alpha": alpha,
                "Validation_RMSE": score,
            })

        best = min(candidates)
        parameters[name] = best[2]

        print(
            name,
            "| Alpha:", best[2],
            "| Validation RMSE:", round(best[0], 6),
            flush=True
        )

    pd.DataFrame(records).to_csv(
        OUTPUT / "refined_parameter_selection.csv",
        index=False
    )

    return parameters


def walk_forward(df, parameters):

    dates = sorted(
        df.loc[
            df["Observation_Date"].between(
                TEST_START, TEST_END
            ),
            "Observation_Date"
        ].unique()
    )

    records = []
    coefficients = []

    for date in dates:

        train = df[
            (df["Observation_Date"] < date)
            & (df["Exit_Date"] < date)
        ]

        test = df[
            df["Observation_Date"] == date
        ]

        if len(train) < 50 or test.empty:
            continue

        assert train["Exit_Date"].max() < date

        for name in MODELS:

            model = fit_model(
                train,
                name,
                parameters.get(name, 0.001)
            )

            predicted = predict(model, test, name)

            output = test[[
                "Ticker",
                "Observation_Date",
                "Entry_Date",
                "Exit_Date",
                TARGET,
            ]].copy()

            output["Model"] = name
            output["Predicted_Return"] = predicted

            records.append(output)

            if name != "M0_Historical_Mean":

                for feature, coefficient in zip(
                    MODELS[name],
                    model.named_steps["model"].coef_
                ):

                    coefficients.append({
                        "Observation_Date": date,
                        "Model": name,
                        "Feature": feature,
                        "Coefficient": coefficient,
                    })

        print(
            pd.Timestamp(date).strftime("%Y-%m"),
            "| Training:", len(train),
            "| Testing:", len(test),
            flush=True
        )

    predictions = pd.concat(
        records, ignore_index=True
    )

    assert np.isfinite(
        predictions["Predicted_Return"]
    ).all()

    assert not predictions.duplicated([
        "Ticker", "Observation_Date", "Model"
    ]).any()

    assert (
        predictions.groupby("Model")
        .size().nunique() == 1
    )

    pd.DataFrame(coefficients).to_csv(
        OUTPUT / "refined_coefficients.csv",
        index=False
    )

    return predictions


def evaluate(predictions):

    benchmark = predictions[
        predictions["Model"] == "M0_Historical_Mean"
    ][[
        "Ticker",
        "Observation_Date",
        "Predicted_Return",
    ]].rename(columns={
        "Predicted_Return": "Benchmark_Prediction"
    })

    results = []

    for name, group in predictions.groupby("Model"):

        group = group.merge(
            benchmark,
            on=["Ticker", "Observation_Date"],
            validate="one_to_one"
        )

        assert len(group) == len(benchmark)

        actual = group[TARGET]
        predicted = group["Predicted_Return"]

        errors = actual - predicted

        benchmark_errors = (
            actual - group["Benchmark_Prediction"]
        )

        rank_ic = []

        for _, month in group.groupby(
            "Observation_Date"
        ):

            if month["Predicted_Return"].nunique() > 1:

                rank_ic.append(
                    month["Predicted_Return"].corr(
                        month[TARGET],
                        method="spearman"
                    )
                )

        results.append({
            "Model": name,
            "Observations": len(group),
            "RMSE": np.sqrt(np.mean(errors ** 2)),
            "MAE": np.mean(np.abs(errors)),
            "Directional_Accuracy": np.mean(
                np.sign(actual) == np.sign(predicted)
            ),
            "Out_of_Sample_R2": (
                1 - np.sum(errors ** 2)
                / np.sum(benchmark_errors ** 2)
            ),
            "Mean_Rank_IC": (
                np.nanmean(rank_ic)
                if rank_ic else np.nan
            ),
            "Positive_Predictions_Pct":
                100 * np.mean(predicted > 0),
        })

    return pd.DataFrame(results)


if __name__ == "__main__":

    dataset = load_dataset()

    print("\nREFINED PREDICTIVE EXPERIMENT")
    print("Observations:", len(dataset))
    print("Companies:", dataset["Ticker"].nunique())

    parameters = select_parameters(dataset)

    predictions = walk_forward(
        dataset, parameters
    )

    performance = evaluate(predictions)

    predictions.to_csv(
        OUTPUT / "refined_predictions.csv",
        index=False
    )

    performance.to_csv(
        OUTPUT / "refined_performance.csv",
        index=False
    )

    pd.DataFrame([
        {"Model": name, "Alpha": alpha}
        for name, alpha in parameters.items()
    ]).to_csv(
        OUTPUT / "refined_optimal_parameters.csv",
        index=False
    )

    print("\nREFINED PREDICTIVE PERFORMANCE")

    print(
        performance.round(6).to_string(index=False)
    )

    print("\nRefined predictive evaluation completed.")
