"""
IntrinsicIQ - Multicollinearity Diagnostics
ISE 537 Final Project
"""

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import (
    variance_inflation_factor,
)

from src.intelligence.feature_engineering import (
    MARKET_OLS_FEATURES,
    FUNDAMENTAL_OLS_FEATURES,
    INTRINSICIQ_OLS_FEATURES,
    VALUATION_REPLACEMENT_FEATURES,
    LASSO_FEATURES,
)


def analyze_multicollinearity(dataset, features):

    X = dataset[features].copy()

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Non-finite feature values detected.")

    if (X.std() == 0).any():
        raise ValueError("Constant features detected.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Include regression intercept.
    X_design = np.column_stack([
        np.ones(len(X_scaled)),
        X_scaled
    ])

    rank = np.linalg.matrix_rank(X_design)

    print("\nMATRIX RANK")
    print("Design matrix columns:", X_design.shape[1])
    print("Matrix rank:", rank)
    print("Full rank:", rank == X_design.shape[1])

    print("\nCONDITION NUMBER")
    print(np.linalg.cond(X_design))

    # Correlation analysis.
    correlation = X.corr()

    print("\nCORRELATION MATRIX")
    print(correlation.round(3).to_string())

    print("\nHIGHLY CORRELATED FEATURE PAIRS")

    for i in range(len(features)):
        for j in range(i + 1, len(features)):

            corr = correlation.iloc[i, j]

            if abs(corr) >= 0.80:
                print(
                    features[i],
                    "|",
                    features[j],
                    "|",
                    round(corr, 4)
                )

    # Variance inflation factors.
    vif = pd.DataFrame({
        "Feature": features,
        "VIF": [
            variance_inflation_factor(X_design, i + 1)
            for i in range(len(features))
        ]
    })

    vif = vif.sort_values(
        "VIF", ascending=False
    )

    print("\nVARIANCE INFLATION FACTORS")
    print(vif.to_string(index=False))

    return correlation, vif


if __name__ == "__main__":

    dataset = pd.read_csv(
        "results/research_dataset.csv",
        parse_dates=["Observation_Date", "Exit_Date"]
    )

    dataset = dataset[
         ~dataset["Ticker"].isin(["HD", "JNJ"])
    ].copy()

    training_data = dataset[
         (dataset["Observation_Date"] < "2022-01-01")
         & (dataset["Exit_Date"] < "2022-01-01")
    ].copy()

    models = {
        "Market OLS": MARKET_OLS_FEATURES,
        "Fundamental OLS": FUNDAMENTAL_OLS_FEATURES,
        "IntrinsicIQ OLS": INTRINSICIQ_OLS_FEATURES,
        "Valuation Replacement OLS":
            VALUATION_REPLACEMENT_FEATURES,
        "IntrinsicIQ LASSO": LASSO_FEATURES,
    }

    for name, features in models.items():

        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)

        print("Training observations:", len(training_data))
        print("Number of features:", len(features))

        correlation, vif = analyze_multicollinearity(
            training_data,
            features
        )