"""
IntrinsicIQ - Chronological Parameter Selection
ISE 537 Final Project

Selects LASSO regularization parameters using
expanding-window cross-validation.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.intelligence.feature_engineering import TARGET

from src.intelligence.predictive_models import (
    fit_predictive_model,
    predict_returns,
    calculate_prediction_metrics,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

LASSO_MODELS = [
    "M4_Fundamental_LASSO",
    "M5_IntrinsicIQ_LASSO",
]

ALPHA_GRID = np.logspace(-5, -1, 21)

VALIDATION_YEARS = [
    2018,
    2019,
    2020,
    2021,
]


def create_validation_folds(dataset):

    folds = []

    for year in VALIDATION_YEARS:

        validation_start = pd.Timestamp(
            f"{year}-01-01"
        )

        validation_end = pd.Timestamp(
            f"{year + 1}-01-01"
        )

        training = dataset[
            (
                dataset["Observation_Date"]
                < validation_start
            )
            & (
                dataset["Exit_Date"]
                < validation_start
            )
        ].copy()

        validation = dataset[
            (
                dataset["Observation_Date"]
                >= validation_start
            )
            & (
                dataset["Observation_Date"]
                < validation_end
            )
            & (
                dataset["Exit_Date"]
                < validation_end
            )
        ].copy()

        if training.empty or validation.empty:
            raise ValueError(
                f"Empty validation fold: {year}"
            )

        assert (
            training["Exit_Date"].max()
            < validation["Observation_Date"].min()
        )

        folds.append({
            "Validation_Year": year,
            "Training": training,
            "Validation": validation,
        })

    return folds


def optimize_lasso(dataset, model_name):

    folds = create_validation_folds(dataset)

    results = []

    for alpha in ALPHA_GRID:

        for fold in folds:

            training = fold["Training"]
            validation = fold["Validation"]

            model = fit_predictive_model(
                training,
                model_name,
                alpha=float(alpha)
            )

            predictions = predict_returns(
                model,
                validation,
                model_name
            )

            metrics = calculate_prediction_metrics(
                validation[TARGET],
                predictions
            )

            estimator = model.named_steps["model"]

            selected_features = int(
                np.sum(
                    np.abs(estimator.coef_) > 1e-10
                )
            )

            results.append({
                "Model": model_name,
                "Alpha": float(alpha),

                "Validation_Year":
                    fold["Validation_Year"],

                "Training_Observations":
                    len(training),

                "Validation_Observations":
                    len(validation),

                "Selected_Features":
                    selected_features,

                **metrics
            })

    details = pd.DataFrame(results)

    summary = (
        details.groupby(
            ["Model", "Alpha"],
            as_index=False
        )
        .agg(
            Mean_RMSE=("RMSE", "mean"),
            Std_RMSE=("RMSE", "std"),
            Mean_MAE=("MAE", "mean"),

            Mean_Directional_Accuracy=(
                "Directional_Accuracy",
                "mean"
            ),

            Mean_Selected_Features=(
                "Selected_Features",
                "mean"
            )
        )
    )

    summary = summary.sort_values(
        ["Mean_RMSE", "Alpha"],
        ascending=[True, False]
    ).reset_index(drop=True)

    best = summary.iloc[0]

    return details, summary, best


if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = pd.read_csv(
        OUTPUT_DIR / "research_dataset.csv",
        parse_dates=[
            "Observation_Date",
            "Exit_Date"
        ]
    )

    # Primary research population.
    dataset = dataset[
        ~dataset["Ticker"].isin(["HD", "JNJ"])
    ].copy()

    # Protect the final out-of-sample period.
    development_data = dataset[
        (
            dataset["Observation_Date"]
            < "2022-01-01"
        )
        & (
            dataset["Exit_Date"]
            < "2022-01-01"
        )
    ].copy()

    print("\nDEVELOPMENT DATASET")
    print("Observations:", len(development_data))
    print("Companies:", development_data["Ticker"].nunique())

    folds = create_validation_folds(
        development_data
    )

    print("\nCHRONOLOGICAL VALIDATION FOLDS")

    for fold in folds:

        training = fold["Training"]
        validation = fold["Validation"]

        print(
            "Year:", fold["Validation_Year"],
            "| Training:", len(training),
            "| Validation:", len(validation)
        )

    all_details = []
    all_summaries = []
    best_parameters = []

    for model_name in LASSO_MODELS:

        print("\n" + "=" * 60)
        print("OPTIMIZING:", model_name)
        print("=" * 60)

        details, summary, best = optimize_lasso(
            development_data,
            model_name
        )

        all_details.append(details)
        all_summaries.append(summary)

        best_parameters.append({
            "Model": model_name,
            "Best_Alpha": best["Alpha"],
            "Mean_Validation_RMSE": best["Mean_RMSE"],
            "Mean_Validation_MAE": best["Mean_MAE"],

            "Mean_Selected_Features":
                best["Mean_Selected_Features"]
        })

        print("\nTOP FIVE PARAMETER CONFIGURATIONS")

        print(
            summary.head(5).to_string(index=False)
        )

        print("\nSELECTED ALPHA:", best["Alpha"])
        print("Validation RMSE:", best["Mean_RMSE"])

        if best["Alpha"] in [
            ALPHA_GRID.min(),
            ALPHA_GRID.max()
        ]:
            print(
                "WARNING: Best alpha is at "
                "the search-grid boundary."
            )

    details_df = pd.concat(
        all_details,
        ignore_index=True
    )

    summary_df = pd.concat(
        all_summaries,
        ignore_index=True
    )

    best_df = pd.DataFrame(best_parameters)

    details_df.to_csv(
        OUTPUT_DIR / "lasso_cv_details.csv",
        index=False
    )

    summary_df.to_csv(
        OUTPUT_DIR / "lasso_cv_summary.csv",
        index=False
    )

    best_df.to_csv(
        OUTPUT_DIR / "optimal_parameters.csv",
        index=False
    )

    print("\nFINAL SELECTED PARAMETERS")
    print(best_df.to_string(index=False))

    print("\nTotal model fits:", len(details_df))

    print("\nParameter selection completed.")
    print("Final test period was not used.")