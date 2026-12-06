"""
IntrinsicIQ - Predictive Model Engine
ISE 537 Final Project

Implements historical mean, OLS and LASSO models
for one-month equity return prediction.
"""

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor

from src.intelligence.feature_engineering import (
    MODEL_FEATURES,
    TARGET,
)


MODEL_NAMES = [
    "M0_Historical_Mean",
    *MODEL_FEATURES.keys()
]


def create_model(model_name, alpha=0.001):

    if model_name == "M0_Historical_Mean":

        return DummyRegressor(
            strategy="mean"
        )

    if model_name not in MODEL_FEATURES:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    if model_name.endswith("_OLS"):

        estimator = LinearRegression()

    elif model_name.endswith("_LASSO"):

        estimator = Lasso(
            alpha=alpha,
            max_iter=100000,
            tol=1e-7
        )

    else:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", estimator)
    ])


def get_model_inputs(dataset, model_name):

    if model_name == "M0_Historical_Mean":

        return np.zeros(
            (len(dataset), 1)
        )

    features = MODEL_FEATURES[model_name]

    X = dataset[features].to_numpy(
        dtype=float
    )

    if not np.isfinite(X).all():

        raise ValueError(
            "Non-finite model inputs detected."
        )

    return X


def fit_predictive_model(
    training_data,
    model_name,
    alpha=0.001
):

    X_train = get_model_inputs(
        training_data,
        model_name
    )

    y_train = training_data[TARGET].to_numpy(
        dtype=float
    )

    if not np.isfinite(y_train).all():

        raise ValueError(
            "Non-finite target values detected."
        )

    model = create_model(
        model_name,
        alpha=alpha
    )

    model.fit(X_train, y_train)

    return model


def predict_returns(
    model,
    dataset,
    model_name
):

    X = get_model_inputs(
        dataset,
        model_name
    )

    predictions = model.predict(X)

    if not np.isfinite(predictions).all():

        raise ValueError(
            "Non-finite predictions detected."
        )

    return predictions


def extract_coefficients(model, model_name):

    if model_name == "M0_Historical_Mean":

        return pd.DataFrame({
            "Feature": ["Intercept"],
            "Coefficient": [
                float(model.constant_.ravel()[0])
            ]
        })

    estimator = model.named_steps["model"]
    scaler = model.named_steps["scaler"]

    features = MODEL_FEATURES[model_name]

    standardized = estimator.coef_

    original = (
        standardized / scaler.scale_
    )

    coefficients = pd.DataFrame({
        "Feature": features,
        "Standardized_Coefficient": standardized,
        "Original_Scale_Coefficient": original,
        "Selected": np.abs(standardized) > 1e-10
    })

    return coefficients


def calculate_prediction_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mse = np.mean(errors ** 2)

    rmse = np.sqrt(mse)

    mae = np.mean(np.abs(errors))

    directional_accuracy = np.mean(
        np.sign(actual) == np.sign(predicted)
    )

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "Directional_Accuracy": directional_accuracy
    }


if __name__ == "__main__":

    dataset = pd.read_csv(
        "results/research_dataset.csv",
        parse_dates=[
            "Observation_Date",
            "Exit_Date"
        ]
    )

    # Primary research population.
    dataset = dataset[
        ~dataset["Ticker"].isin(["HD", "JNJ"])
    ].copy()

    # Initial training period.
    training_data = dataset[
        (dataset["Observation_Date"] < "2022-01-01")
        & (dataset["Exit_Date"] < "2022-01-01")
    ].copy()

    print("\nPRIMARY RESEARCH DATASET")
    print("Total observations:", len(dataset))
    print("Companies:", dataset["Ticker"].nunique())
    print("Training observations:", len(training_data))

    results = []

    for model_name in MODEL_NAMES:

        print("\n" + "=" * 60)
        print(model_name)
        print("=" * 60)

        model = fit_predictive_model(
            training_data,
            model_name,
            alpha=0.001
        )

        predictions = predict_returns(
            model,
            training_data,
            model_name
        )

        metrics = calculate_prediction_metrics(
            training_data[TARGET],
            predictions
        )

        print("\nTRAINING METRICS")

        for metric, value in metrics.items():

            print(f"{metric}: {value:.6f}")

        coefficients = extract_coefficients(
            model,
            model_name
        )

        print("\nMODEL COEFFICIENTS")
        print(
            coefficients.to_string(index=False)
        )

        results.append({
            "Model": model_name,
            **metrics
        })

    results_df = pd.DataFrame(results)

    print("\nINITIAL TRAINING PERFORMANCE")
    print(
        results_df.to_string(index=False)
    )

    print("\nAll six models executed successfully.")