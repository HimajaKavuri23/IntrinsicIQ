"""
IntrinsicIQ - Out-of-Sample Prediction Diagnostics
ISE 537 Final Project

Evaluates prediction distributions and cross-sectional
stock-ranking capabilities.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

TARGET = "Forward_Return_1M"


def analyze_predictions(predictions):

    results = []

    for model, group in predictions.groupby("Model"):

        actual = group[TARGET]
        predicted = group["Predicted_Return"]

        results.append({
            "Model": model,
            "Observations": len(group),

            "Actual_Positive_Pct":
                100 * (actual > 0).mean(),

            "Predicted_Positive_Pct":
                100 * (predicted > 0).mean(),

            "Predicted_Negative_Pct":
                100 * (predicted < 0).mean(),

            "Mean_Prediction": predicted.mean(),
            "Prediction_Std": predicted.std(),
            "Minimum_Prediction": predicted.min(),
            "Maximum_Prediction": predicted.max(),

            "Actual_Predicted_Correlation":
                actual.corr(predicted),

            "Mean_Prediction_Error":
                (predicted - actual).mean(),
        })

    return pd.DataFrame(results)


def calculate_information_coefficients(predictions):

    rows = []

    for (model, date), group in predictions.groupby(
        ["Model", "Observation_Date"]
    ):

        if (
            len(group) < 3
            or group["Predicted_Return"].nunique() < 2
            or group[TARGET].nunique() < 2
        ):
            continue

        pearson_ic = group["Predicted_Return"].corr(
            group[TARGET]
        )

        rank_ic = group["Predicted_Return"].corr(
            group[TARGET],
            method="spearman"
        )

        rows.append({
            "Model": model,
            "Observation_Date": date,
            "Pearson_IC": pearson_ic,
            "Rank_IC": rank_ic,
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":

    predictions = pd.read_csv(
        OUTPUT_DIR / "walk_forward_predictions.csv",
        parse_dates=["Observation_Date"]
    )

    diagnostics = analyze_predictions(predictions)

    print("\nPREDICTION DISTRIBUTION DIAGNOSTICS\n")

    print(
        diagnostics.round(6).to_string(index=False)
    )

    ic = calculate_information_coefficients(
        predictions
    )

    if not ic.empty:

        summary = (
            ic.groupby("Model")
            .agg(
                Months=("Rank_IC", "count"),

                Mean_Pearson_IC=(
                    "Pearson_IC", "mean"
                ),

                Mean_Rank_IC=(
                    "Rank_IC", "mean"
                ),

                Rank_IC_Std=(
                    "Rank_IC", "std"
                ),

                Positive_Rank_IC_Pct=(
                    "Rank_IC",
                    lambda x: 100 * (x > 0).mean()
                ),
            )
            .reset_index()
        )

        print("\nCROSS-SECTIONAL RANKING PERFORMANCE\n")

        print(
            summary.round(6).to_string(index=False)
        )

        ic.to_csv(
            OUTPUT_DIR / "monthly_information_coefficients.csv",
            index=False
        )

        summary.to_csv(
            OUTPUT_DIR / "information_coefficient_summary.csv",
            index=False
        )

    diagnostics.to_csv(
        OUTPUT_DIR / "prediction_diagnostics.csv",
        index=False
    )

    print("\nPrediction diagnostics completed.")