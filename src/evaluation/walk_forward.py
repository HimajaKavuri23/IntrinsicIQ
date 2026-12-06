"""
IntrinsicIQ - Walk-Forward Validation Engine
ISE 537 Final Project

Evaluates predictive models using expanding-window
out-of-sample forecasts.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning

from src.intelligence.feature_engineering import TARGET

from src.intelligence.predictive_models import (
    MODEL_NAMES,
    fit_predictive_model,
    predict_returns,
    calculate_prediction_metrics,
    extract_coefficients,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

TEST_START = pd.Timestamp("2022-01-01")
TEST_END = pd.Timestamp("2025-11-01")

EXCLUDED_TICKERS = ["HD", "JNJ"]


def load_research_data():

    dataset = pd.read_csv(
        OUTPUT_DIR / "research_dataset.csv",
        parse_dates=[
            "Observation_Date",
            "Entry_Date",
            "Exit_Date",
        ]
    )

    dataset = dataset[
        ~dataset["Ticker"].isin(EXCLUDED_TICKERS)
    ].copy()

    return dataset.sort_values(
        ["Observation_Date", "Ticker"]
    ).reset_index(drop=True)


def load_optimal_parameters():

    parameters = pd.read_csv(
        OUTPUT_DIR / "optimal_parameters.csv"
    )

    return dict(
        zip(
            parameters["Model"],
            parameters["Best_Alpha"]
        )
    )


def run_walk_forward(dataset, optimal_parameters):

    test_dates = sorted(
        dataset.loc[
            dataset["Observation_Date"].between(
                TEST_START, TEST_END
            ),
            "Observation_Date"
        ].unique()
    )

    all_predictions = []
    all_coefficients = []
    training_history = []

    for date in test_dates:

        date = pd.Timestamp(date)

        # Only use fully realized historical returns.
        training = dataset[
            (dataset["Observation_Date"] < date)
            & (dataset["Exit_Date"] < date)
        ].copy()

        testing = dataset[
            dataset["Observation_Date"] == date
        ].copy()

        if training.empty or testing.empty:
            continue

        assert training["Exit_Date"].max() < date

        assert (
            testing["Entry_Date"] >= date
        ).all()

        print(
            f"Forecasting {date:%Y-%m} | "
            f"Training: {len(training)} | "
            f"Testing: {len(testing)}"
        )

        for model_name in MODEL_NAMES:

            alpha = optimal_parameters.get(
                model_name, 0.001
            )

            with warnings.catch_warnings():

                # Do not silently accept failed convergence.
                warnings.simplefilter(
                    "error", ConvergenceWarning
                )

                try:

                    model = fit_predictive_model(
                        training,
                        model_name,
                        alpha=alpha
                    )

                except ConvergenceWarning as error:

                    raise RuntimeError(
                        f"Convergence failure: "
                        f"{model_name}, {date:%Y-%m}"
                    ) from error

            predictions = predict_returns(
                model,
                testing,
                model_name
            )

            train_predictions = predict_returns(
                model,
                training,
                model_name
            )

            train_metrics = calculate_prediction_metrics(
                training[TARGET],
                train_predictions
            )

            training_history.append({
                "Model": model_name,
                "Observation_Date": date,
                "Training_Observations": len(training),
                "Training_RMSE": train_metrics["RMSE"],
                "Training_MAE": train_metrics["MAE"],
                "Training_Directional_Accuracy":
                    train_metrics["Directional_Accuracy"],
                "Latest_Training_Exit_Date":
                    training["Exit_Date"].max(),
            })

            result = testing[
                [
                    "Ticker",
                    "Observation_Date",
                    "Entry_Date",
                    "Exit_Date",
                    TARGET,
                ]
            ].copy()

            result["Model"] = model_name
            result["Predicted_Return"] = predictions

            result["Training_Observations"] = len(
                training
            )

            result["Latest_Training_Exit_Date"] = (
                training["Exit_Date"].max()
            )

            result["Alpha"] = (
                alpha
                if model_name.endswith("_LASSO")
                else np.nan
            )

            all_predictions.append(result)

            coefficients = extract_coefficients(
                model, model_name
            )

            coefficients["Model"] = model_name
            coefficients["Observation_Date"] = date

            all_coefficients.append(coefficients)

    if not all_predictions:

        raise RuntimeError(
            "No out-of-sample predictions generated."
        )

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    coefficients_df = pd.concat(
        all_coefficients,
        ignore_index=True
    )

    training_df = pd.DataFrame(training_history)

    return (
        predictions_df,
        coefficients_df,
        training_df
    )


def evaluate_out_of_sample(predictions):

    benchmark = predictions[
        predictions["Model"] == "M0_Historical_Mean"
    ][
        [
            "Ticker",
            "Observation_Date",
            "Predicted_Return"
        ]
    ].rename(
        columns={
            "Predicted_Return": "Benchmark_Return"
        }
    )

    results = []

    for model_name, group in predictions.groupby("Model"):

        comparison = group.merge(
            benchmark,
            on=["Ticker", "Observation_Date"],
            how="left",
            validate="one_to_one"
        )

        assert len(comparison) == len(benchmark)
        assert comparison["Benchmark_Return"].notna().all()

        actual = comparison[TARGET].to_numpy()

        predicted = comparison[
            "Predicted_Return"
        ].to_numpy()

        benchmark_prediction = comparison[
            "Benchmark_Return"
        ].to_numpy()

        metrics = calculate_prediction_metrics(
            actual, predicted
        )

        model_sse = np.sum(
            (actual - predicted) ** 2
        )

        benchmark_sse = np.sum(
            (actual - benchmark_prediction) ** 2
        )

        oos_r2 = (
            1 - model_sse / benchmark_sse
            if benchmark_sse > 0
            else np.nan
        )

        results.append({
            "Model": model_name,
            "Test_Observations": len(comparison),
            **metrics,
            "Out_of_Sample_R2": oos_r2,
        })

    return pd.DataFrame(results).sort_values("Model")


def validate_predictions(predictions):

    assert not predictions.duplicated(
        ["Model", "Ticker", "Observation_Date"]
    ).any()

    assert (
        predictions["Latest_Training_Exit_Date"]
        < predictions["Observation_Date"]
    ).all()

    assert (
        predictions["Entry_Date"]
        >= predictions["Observation_Date"]
    ).all()

    assert (
        predictions["Exit_Date"]
        > predictions["Entry_Date"]
    ).all()

    assert np.isfinite(
        predictions["Predicted_Return"]
    ).all()

    counts = predictions.groupby("Model").size()

    assert counts.nunique() == 1

    print("\nAll prediction validation checks passed.")


if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = load_research_data()

    optimal_parameters = load_optimal_parameters()

    print("\nWALK-FORWARD EXPERIMENT")
    print("Companies:", dataset["Ticker"].nunique())
    print("Total observations:", len(dataset))
    print("Test start:", TEST_START.date())
    print("Test end:", TEST_END.date())

    print("\nSELECTED LASSO PARAMETERS")

    for model, alpha in optimal_parameters.items():
        print(model, alpha)

    predictions, coefficients, training = (
        run_walk_forward(
            dataset,
            optimal_parameters
        )
    )

    validate_predictions(predictions)

    performance = evaluate_out_of_sample(
        predictions
    )

    print("\nOUT-OF-SAMPLE PERFORMANCE")
    print(
        performance.round(6).to_string(index=False)
    )

    print("\nPREDICTIONS BY MODEL")
    print(predictions.groupby("Model").size())

    print("\nTOTAL FORECASTS:", len(predictions))

    print(
        "Forecast months:",
        predictions["Observation_Date"].nunique()
    )

    print("\nAVERAGE TRAINING RMSE")

    print(
        training.groupby("Model")["Training_RMSE"]
        .mean()
        .round(6)
        .to_string()
    )

    predictions.to_csv(
        OUTPUT_DIR / "walk_forward_predictions.csv",
        index=False
    )

    coefficients.to_csv(
        OUTPUT_DIR / "walk_forward_coefficients.csv",
        index=False
    )

    training.to_csv(
        OUTPUT_DIR / "walk_forward_training.csv",
        index=False
    )

    performance.to_csv(
        OUTPUT_DIR / "out_of_sample_performance.csv",
        index=False
    )

    print("\nWalk-forward evaluation completed.")