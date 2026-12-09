"""
IntrinsicIQ - Enhanced Predictive Intelligence
ISE 537 Final Project

Implements:
- Benchmark-relative return prediction
- Multi-horizon forecasting
- LASSO regression
- Logistic classification
- Chronological parameter optimization
- Walk-forward evaluation
- Time-dependent statistical confidence intervals
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from src.evaluation.refined_prediction import Winsorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    brier_score_loss,
)

from src.data.market_history import fetch_market_history

from src.intelligence.feature_engineering import (
    MARKET_FEATURES,
    FUNDAMENTAL_OLS_FEATURES,
    LASSO_FEATURES,
)

from src.evaluation.v2_evaluation import V2_FEATURES


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

HORIZONS = [1, 3, 6, 12]

TEST_START = pd.Timestamp("2022-01-01")
TEST_END = pd.Timestamp("2025-12-31")

ALPHA_GRID = np.logspace(-5, -1, 13)
C_GRID = np.logspace(-3, 2, 11)

RANDOM_SEED = 42
BOOTSTRAP_ITERATIONS = 2000

TARGET = "Excess_Return"
CLASS_TARGET = "Outperformed"

FEATURE_SETS = {
    "Market": MARKET_FEATURES,

    "Fundamental":
        FUNDAMENTAL_OLS_FEATURES,

    "IntrinsicIQ_V1":
        LASSO_FEATURES,

    "IntrinsicIQ_V2":
        FUNDAMENTAL_OLS_FEATURES + V2_FEATURES,

    "Adaptive_Gap_Only":
        FUNDAMENTAL_OLS_FEATURES
        + ["Adaptive_Valuation_Gap"],
}


# ============================================================
# 1. MULTI-HORIZON TARGET CONSTRUCTION
# ============================================================

def prepare_prices(market_data):

    prices = market_data[
        ["Date", "Adj Close"]
    ].copy()

    prices["Date"] = pd.to_datetime(
        prices["Date"]
    )

    prices = (
        prices.dropna()
        .drop_duplicates("Date")
        .sort_values("Date")
    )

    return prices.set_index("Date")["Adj Close"]


def calculate_relative_target(
    aligned,
    observation_date,
    horizon
):

    observation_date = pd.Timestamp(
        observation_date
    )

    target_date = (
        observation_date
        + pd.DateOffset(months=horizon)
    )

    # Require identical stock and benchmark
    # trading dates.

    entry = aligned.loc[
        aligned.index >= observation_date
    ]

    exit_data = aligned.loc[
        aligned.index >= target_date
    ]

    if entry.empty or exit_data.empty:
        return None

    entry_date = entry.index[0]
    exit_date = exit_data.index[0]

    if exit_date > TEST_END:
        return None

    if exit_date <= entry_date:
        return None

    if (entry_date - observation_date).days > 7:
        return None

    if (exit_date - target_date).days > 7:
        return None

    entry_row = entry.iloc[0]
    exit_row = exit_data.iloc[0]

    if (entry_row <= 0).any():
        return None

    stock_return = (
        exit_row["Stock"]
        / entry_row["Stock"] - 1
    )

    benchmark_return = (
        exit_row["Benchmark"]
        / entry_row["Benchmark"] - 1
    )

    excess_return = (
        stock_return - benchmark_return
    )

    return {
        "Entry_Date": entry_date,
        "Exit_Date": exit_date,
        "Horizon_Months": horizon,
        "Stock_Return": stock_return,
        "Benchmark_Return": benchmark_return,
        "Excess_Return": excess_return,
        "Outperformed": int(excess_return > 0),
    }


def build_enhanced_dataset():

    baseline = pd.read_csv(
        OUTPUT_DIR / "v2_research_dataset.csv",
        parse_dates=["Observation_Date"]
    )

    benchmark = prepare_prices(
        fetch_market_history(
            "SPY",
            start="2015-01-01",
            end="2026-01-01"
        )
    )

    results = []

    for ticker, company in baseline.groupby("Ticker"):

        print(f"Constructing targets: {ticker}")

        stock = prepare_prices(
            fetch_market_history(
                ticker,
                start="2015-01-01",
                end="2026-01-01"
            )
        )

        aligned = pd.concat(
            [
                stock.rename("Stock"),
                benchmark.rename("Benchmark"),
            ],
            axis=1,
            join="inner"
        ).dropna().sort_index()

        for _, row in company.iterrows():

            for horizon in HORIZONS:

                target = calculate_relative_target(
                    aligned,
                    row["Observation_Date"],
                    horizon
                )

                if target is None:
                    continue

                record = row.to_dict()
                record.update(target)

                results.append(record)

    if not results:
        raise RuntimeError(
            "No enhanced observations generated."
        )

    dataset = pd.DataFrame(results)

    dataset = dataset.sort_values([
        "Horizon_Months",
        "Observation_Date",
        "Ticker"
    ]).reset_index(drop=True)

    return dataset


# ============================================================
# 2. DATASET VALIDATION
# ============================================================

def validate_dataset(dataset):

    assert not dataset.duplicated([
        "Ticker",
        "Observation_Date",
        "Horizon_Months"
    ]).any()

    assert (
        dataset["Entry_Date"]
        >= dataset["Observation_Date"]
    ).all()

    assert (
        dataset["Exit_Date"]
        > dataset["Entry_Date"]
    ).all()

    assert (
        dataset["Exit_Date"] <= TEST_END
    ).all()

    assert np.allclose(
        dataset[TARGET],
        dataset["Stock_Return"]
        - dataset["Benchmark_Return"]
    )

    assert (
        dataset[CLASS_TARGET]
        == (dataset[TARGET] > 0).astype(int)
    ).all()

    features = sorted(set(
        feature
        for group in FEATURE_SETS.values()
        for feature in group
    ))

    assert not np.isinf(
        dataset[features].to_numpy(dtype=float)
    ).any()

    assert np.isfinite(
        dataset[TARGET].to_numpy(dtype=float)
    ).all()

    print("\nEnhanced dataset validation passed.")


# ============================================================
# 3. MODEL CONSTRUCTION
# ============================================================

def create_regression(alpha):

    return Pipeline([
        ("imputer", SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )),
        ("winsorizer", Winsorizer()),
        ("scaler", StandardScaler()),

        ("model", Lasso(
            alpha=float(alpha),
            max_iter=100000,
            tol=1e-6
        )),
    ])


def create_classifier(c):

    return Pipeline([
        ("imputer", SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )),
        ("winsorizer", Winsorizer()),
        ("scaler", StandardScaler()),

        ("model", LogisticRegression(
            C=float(c),
            max_iter=10000,
            random_state=RANDOM_SEED
        )),
    ])


def fit_safely(model, X, y):

    with warnings.catch_warnings():

        warnings.simplefilter(
            "error",
            ConvergenceWarning
        )

        model.fit(X, y)

    return model


# ============================================================
# 4. CHRONOLOGICAL VALIDATION FOLDS
# ============================================================

def get_validation_folds(dataset):

    development = dataset[
        (dataset["Observation_Date"] < TEST_START)
        & (dataset["Exit_Date"] < TEST_START)
    ]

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
        ]

        if len(training) < 50:
            continue

        if len(validation) < 20:
            continue

        if training[CLASS_TARGET].nunique() < 2:
            continue

        folds.append((training, validation))

    return folds


# ============================================================
# 5. HYPERPARAMETER OPTIMIZATION
# ============================================================

def optimize_models(dataset, features):

    folds = get_validation_folds(dataset)

    if len(folds) < 2:

        raise RuntimeError(
            "Insufficient chronological validation folds."
        )

    regression_results = []
    classification_results = []

    for alpha in ALPHA_GRID:

        errors = []

        try:

            for training, validation in folds:

                model = fit_safely(
                    create_regression(alpha),
                    training[features],
                    training[TARGET]
                )

                prediction = model.predict(
                    validation[features]
                )

                rmse = np.sqrt(
                    np.mean(
                        (
                            validation[TARGET].to_numpy()
                            - prediction
                        ) ** 2
                    )
                )

                errors.append(rmse)

        except ConvergenceWarning:
            continue

        regression_results.append((
            np.mean(errors),
            -float(alpha),
            float(alpha)
        ))

    for c in C_GRID:

        errors = []

        try:

            for training, validation in folds:

                model = fit_safely(
                    create_classifier(c),
                    training[features],
                    training[CLASS_TARGET]
                )

                probability = model.predict_proba(
                    validation[features]
                )[:, 1]

                error = brier_score_loss(
                    validation[CLASS_TARGET],
                    probability
                )

                errors.append(error)

        except ConvergenceWarning:
            continue

        classification_results.append((
            np.mean(errors),
            float(c)
        ))

    if not regression_results:
        raise RuntimeError(
            "No converged regression configurations."
        )

    if not classification_results:
        raise RuntimeError(
            "No converged classification configurations."
        )

    best_regression = min(regression_results)
    best_classifier = min(classification_results)

    return {
        "Alpha": best_regression[2],
        "C": best_classifier[1],

        "Validation_RMSE":
            best_regression[0],

        "Validation_Brier":
            best_classifier[0],

        "Validation_Folds": len(folds),
    }


# ============================================================
# 6. WALK-FORWARD PREDICTION
# ============================================================

def walk_forward(dataset):

    results = []
    parameters = []

    for horizon in HORIZONS:

        data = dataset[
            dataset["Horizon_Months"] == horizon
        ].copy()

        print("\n" + "=" * 60)
        print(f"HORIZON: {horizon} MONTHS")
        print("=" * 60)

        selected = {}

        for name, features in FEATURE_SETS.items():

            configuration = optimize_models(
                data,
                features
            )

            selected[name] = configuration

            parameters.append({
                "Horizon_Months": horizon,
                "Feature_Set": name,
                **configuration
            })

            print(
                name,
                "| Alpha:",
                round(configuration["Alpha"], 6),
                "| C:",
                round(configuration["C"], 6)
            )

        dates = sorted(
            data.loc[
                data["Observation_Date"] >= TEST_START,
                "Observation_Date"
            ].unique()
        )

        for date in dates:

            date = pd.Timestamp(date)

            training = data[
                (data["Observation_Date"] < date)
                & (data["Exit_Date"] < date)
            ]

            testing = data[
                data["Observation_Date"] == date
            ]

            if len(training) < 50 or testing.empty:
                continue

            if training[CLASS_TARGET].nunique() < 2:
                continue

            assert training["Exit_Date"].max() < date

            print(
                f"{date:%Y-%m}"
                f" | Training: {len(training)}"
                f" | Testing: {len(testing)}"
            )

            base = testing[[
                "Ticker",
                "Observation_Date",
                "Entry_Date",
                "Exit_Date",
                "Horizon_Months",
                "Stock_Return",
                "Benchmark_Return",
                TARGET,
                CLASS_TARGET,
            ]].copy()

            base["Training_Observations"] = len(training)

            base["Latest_Training_Exit_Date"] = (
                training["Exit_Date"].max()
            )

            # Naive historical benchmark.

            benchmark = base.copy()

            benchmark["Model"] = "Historical_Mean"

            benchmark["Predicted_Excess_Return"] = (
                training[TARGET].mean()
            )

            benchmark["Outperformance_Probability"] = (
                training[CLASS_TARGET].mean()
            )

            results.append(benchmark)

            for name, features in FEATURE_SETS.items():

                configuration = selected[name]

                regression = fit_safely(
                    create_regression(
                        configuration["Alpha"]
                    ),
                    training[features],
                    training[TARGET]
                )

                classifier = fit_safely(
                    create_classifier(
                        configuration["C"]
                    ),
                    training[features],
                    training[CLASS_TARGET]
                )

                output = base.copy()

                output["Model"] = name

                output["Predicted_Excess_Return"] = (
                    regression.predict(
                        testing[features]
                    )
                )

                output["Outperformance_Probability"] = (
                    classifier.predict_proba(
                        testing[features]
                    )[:, 1]
                )

                results.append(output)

                ols = Pipeline([
                    ("imputer", SimpleImputer(
                        strategy="median",
                        keep_empty_features=True
                    )),
                    ("winsorizer", Winsorizer()),
                    ("scaler", StandardScaler()),
                    ("model", LinearRegression()),
                ])

                ols.fit(
                    training[features],
                    training[TARGET]
                )

                ols_output = output.copy()

                ols_output["Model"] = name + "_OLS"

                ols_output["Predicted_Excess_Return"] = (
                    ols.predict(testing[features])
                )

                results.append(ols_output)

    if not results:

        raise RuntimeError(
            "No walk-forward forecasts generated."
        )

    predictions = pd.concat(
        results,
        ignore_index=True
    )

    assert (
        predictions["Latest_Training_Exit_Date"]
        < predictions["Observation_Date"]
    ).all()

    assert not predictions.duplicated([
        "Ticker",
        "Observation_Date",
        "Horizon_Months",
        "Model"
    ]).any()

    assert predictions[
        "Outperformance_Probability"
    ].between(0, 1).all()

    return predictions, pd.DataFrame(parameters)


# ============================================================
# 7. PREDICTIVE PERFORMANCE
# ============================================================

def evaluate_performance(predictions):

    results = []
    monthly_rankings = []

    for horizon, horizon_data in predictions.groupby(
        "Horizon_Months"
    ):

        benchmark = horizon_data[
            horizon_data["Model"] == "Historical_Mean"
        ][[
            "Ticker",
            "Observation_Date",
            "Predicted_Excess_Return"
        ]].rename(columns={
            "Predicted_Excess_Return":
                "Baseline_Prediction"
        })

        for name, group in horizon_data.groupby("Model"):

            group = group.merge(
                benchmark,
                on=["Ticker", "Observation_Date"],
                validate="one_to_one"
            )

            assert len(group) == len(benchmark)

            actual = group[TARGET].to_numpy()

            predicted = group[
                "Predicted_Excess_Return"
            ].to_numpy()

            probability = group[
                "Outperformance_Probability"
            ].to_numpy()

            actual_class = group[
                CLASS_TARGET
            ].to_numpy()

            predicted_class = (
                probability >= 0.5
            ).astype(int)

            baseline = group[
                "Baseline_Prediction"
            ].to_numpy()

            errors = actual - predicted

            baseline_sse = np.sum(
                (actual - baseline) ** 2
            )

            rank_ic = []
            probability_ic = []

            for date, month in group.groupby(
                "Observation_Date"
            ):

                if len(month) < 3:
                    continue

                if month[TARGET].nunique() < 2:
                    continue

                return_ic = np.nan
                class_ic = np.nan

                if month[
                    "Predicted_Excess_Return"
                ].nunique() > 1:

                    return_ic = month[
                        "Predicted_Excess_Return"
                    ].corr(
                        month[TARGET],
                        method="spearman"
                    )

                    rank_ic.append(return_ic)

                if month[
                    "Outperformance_Probability"
                ].nunique() > 1:

                    class_ic = month[
                        "Outperformance_Probability"
                    ].corr(
                        month[TARGET],
                        method="spearman"
                    )

                    probability_ic.append(class_ic)

                monthly_rankings.append({
                    "Model": name,
                    "Horizon_Months": horizon,
                    "Observation_Date": date,
                    "Return_Rank_IC": return_ic,
                    "Probability_Rank_IC": class_ic,
                })

            results.append({
                "Model": name,
                "Horizon_Months": horizon,
                "Observations": len(group),

                "RMSE":
                    np.sqrt(np.mean(errors ** 2)),

                "MAE":
                    np.mean(np.abs(errors)),

                "Out_of_Sample_R2":
                    (
                        1 - np.sum(errors ** 2)
                        / baseline_sse
                    )
                    if baseline_sse > 0
                    else np.nan,

                "Regression_Directional_Accuracy":
                    np.mean(
                        (predicted > 0)
                        == (actual > 0)
                    ),

                "Classification_Accuracy":
                    np.mean(
                        predicted_class == actual_class
                    ),

                "Balanced_Accuracy":
                    balanced_accuracy_score(
                        actual_class,
                        predicted_class
                    ),

                "ROC_AUC":
                    roc_auc_score(
                        actual_class,
                        probability
                    )
                    if len(np.unique(actual_class)) == 2
                    else np.nan,

                "Brier_Score":
                    brier_score_loss(
                        actual_class,
                        probability
                    ),

                "Mean_Return_Rank_IC":
                    np.mean(rank_ic)
                    if rank_ic else np.nan,

                "Mean_Probability_Rank_IC":
                    np.mean(probability_ic)
                    if probability_ic else np.nan,

                "Actual_Outperformance_Pct":
                    100 * actual_class.mean(),

                "Positive_Regression_Pct":
                    100 * (predicted > 0).mean(),

                "Positive_Classification_Pct":
                    100 * predicted_class.mean(),
            })

    return (
        pd.DataFrame(results),
        pd.DataFrame(monthly_rankings)
    )


# ============================================================
# 8. TIME-DEPENDENT BOOTSTRAP
# ============================================================

def block_bootstrap_interval(
    values,
    block_length,
    iterations=BOOTSTRAP_ITERATIONS
):

    values = np.asarray(
        values,
        dtype=float
    )

    if not np.isfinite(values).all():
        return np.nan, np.nan

    n = len(values)

    # Avoid presenting unreliable intervals when
    # too few effectively independent blocks exist.

    if n < max(12, 4 * block_length):
        return np.nan, np.nan

    rng = np.random.default_rng(RANDOM_SEED)

    blocks_needed = int(
        np.ceil(n / block_length)
    )

    means = []

    for _ in range(iterations):

        starts = rng.integers(
            0,
            n - block_length + 1,
            size=blocks_needed
        )

        sample = np.concatenate([
            values[start:start + block_length]
            for start in starts
        ])[:n]

        means.append(sample.mean())

    return tuple(
        np.quantile(means, [0.025, 0.975])
    )


def evaluate_statistical_evidence(
    predictions,
    rankings
):

    results = []

    for horizon in HORIZONS:

        block_length = max(3, horizon)

        horizon_rankings = rankings[
            rankings["Horizon_Months"] == horizon
        ]

        for metric in [
            "Return_Rank_IC",
            "Probability_Rank_IC"
        ]:

            pivot = horizon_rankings.pivot(
                index="Observation_Date",
                columns="Model",
                values=metric
            ).sort_index()

            for reference in [
                "Market",
                "Fundamental",
                "IntrinsicIQ_V1"
            ]:

                if not {
                    "IntrinsicIQ_V2",
                    reference
                }.issubset(pivot.columns):

                    continue

                paired = pivot[
                    ["IntrinsicIQ_V2", reference]
                ].dropna()

                difference = (
                    paired["IntrinsicIQ_V2"]
                    - paired[reference]
                )

                lower, upper = (
                    block_bootstrap_interval(
                        difference.to_numpy(),
                        block_length
                    )
                )

                results.append({
                    "Horizon_Months": horizon,
                    "Metric": metric,
                    "Comparison": f"V2_vs_{reference}",
                    "Months": len(difference),

                    "Mean_Improvement":
                        difference.mean(),

                    "CI_Lower_95": lower,
                    "CI_Upper_95": upper,

                    "Positive_Statistical_Evidence":
                        bool(
                            np.isfinite(lower)
                            and lower > 0
                        ),

                    "Block_Length": block_length,
                })

        data = predictions[
            predictions["Horizon_Months"] == horizon
        ].copy()

        data["Squared_Error"] = (
            data[TARGET]
            - data["Predicted_Excess_Return"]
        ) ** 2

        losses = data.groupby([
            "Observation_Date",
            "Model"
        ])["Squared_Error"].mean().unstack()

        for reference in [
            "Historical_Mean",
            "Market",
            "Fundamental",
            "IntrinsicIQ_V1"
        ]:

            if not {
                "IntrinsicIQ_V2",
                reference
            }.issubset(losses.columns):

                continue

            paired = losses[
                ["IntrinsicIQ_V2", reference]
            ].dropna()

            # Positive difference means V2 has
            # lower prediction error.

            difference = (
                paired[reference]
                - paired["IntrinsicIQ_V2"]
            )

            lower, upper = block_bootstrap_interval(
                difference.to_numpy(),
                block_length
            )

            results.append({
                "Horizon_Months": horizon,
                "Metric": "Squared_Error_Reduction",
                "Comparison": f"V2_vs_{reference}",
                "Months": len(difference),

                "Mean_Improvement":
                    difference.mean(),

                "CI_Lower_95": lower,
                "CI_Upper_95": upper,

                "Positive_Statistical_Evidence":
                    bool(
                        np.isfinite(lower)
                        and lower > 0
                    ),

                "Block_Length": block_length,
            })

    return pd.DataFrame(results)


# ============================================================
# 9. COMPLETE EXPERIMENT
# ============================================================

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = build_enhanced_dataset()

    validate_dataset(dataset)

    print("\nMULTI-HORIZON DATASET")

    print(
        dataset.groupby("Horizon_Months")
        .agg(
            Observations=(TARGET, "count"),
            Companies=("Ticker", "nunique"),
            Mean_Excess_Return=(TARGET, "mean"),
            Outperformance_Rate=(CLASS_TARGET, "mean"),
        )
        .round(4)
        .to_string()
    )

    dataset.to_csv(
        OUTPUT_DIR / "enhanced_research_dataset.csv",
        index=False
    )

    predictions, parameters = walk_forward(
        dataset
    )

    performance, rankings = evaluate_performance(
        predictions
    )

    statistics = evaluate_statistical_evidence(
        predictions,
        rankings
    )

    predictions.to_csv(
        OUTPUT_DIR / "enhanced_predictions.csv",
        index=False
    )

    parameters.to_csv(
        OUTPUT_DIR / "enhanced_parameters.csv",
        index=False
    )

    performance.to_csv(
        OUTPUT_DIR / "enhanced_performance.csv",
        index=False
    )

    rankings.to_csv(
        OUTPUT_DIR / "enhanced_rank_ic.csv",
        index=False
    )

    statistics.to_csv(
        OUTPUT_DIR / "enhanced_statistical_evidence.csv",
        index=False
    )

    columns = [
        "Model",
        "Horizon_Months",
        "Observations",
        "RMSE",
        "Out_of_Sample_R2",
        "Balanced_Accuracy",
        "ROC_AUC",
        "Brier_Score",
        "Mean_Return_Rank_IC",
        "Mean_Probability_Rank_IC",
        "Positive_Regression_Pct",
        "Positive_Classification_Pct",
    ]

    print("\nENHANCED PREDICTIVE PERFORMANCE")

    print(
        performance[columns]
        .sort_values([
            "Horizon_Months",
            "RMSE"
        ])
        .round(6)
        .to_string(index=False)
    )

    print("\nSTATISTICAL EVIDENCE")

    print(
        statistics.round(6)
        .to_string(index=False)
    )

    print("\nTOTAL PREDICTIONS:", len(predictions))

    print("\nEnhanced predictive evaluation completed.")