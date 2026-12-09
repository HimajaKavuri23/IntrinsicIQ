"""
IntrinsicIQ V2 - Unified Forecast Validation and Selection

Evaluates competing earnings models using chronological
validation and held-out companies.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.intelligence.forecast_library import (
    generate_forecasts,
    FORECAST_MODELS,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

TARGET = "TTM_Net_Income"

HORIZONS = [1, 2, 3, 4, 5]

DEVELOPMENT_END = pd.Timestamp("2022-01-01")

EVALUATION_END = pd.Timestamp("2025-10-01")

MIN_COMPANY_CASES = 5
MIN_SECTOR_CASES = 15
MIN_GLOBAL_CASES = 30

RANDOM_SEED = 42


def load_panel():

    panel = pd.read_csv(
        OUTPUT_DIR / "v2_financial_panel.csv",
        parse_dates=[
            "Observation_Date",
            "Income_Period_End",
            "Income_Filing_Date",
            "Equity_Filing_Date",
        ]
    )

    assert not panel.duplicated([
        "Ticker", "Observation_Date"
    ]).any()

    assert (
        panel["Income_Filing_Date"]
        < panel["Observation_Date"]
    ).all()

    return panel.sort_values([
        "Ticker", "Observation_Date"
    ])


def split_companies(panel):

    rng = np.random.default_rng(RANDOM_SEED)

    held_out = []

    for sector, group in panel.groupby("Sector"):

        tickers = sorted(group["Ticker"].unique())

        if len(tickers) < 3:
            continue

        count = max(1, int(len(tickers) * 0.20))

        selected = rng.choice(
            tickers,
            size=count,
            replace=False
        )

        held_out.extend(selected.tolist())

    return set(held_out)


def smape(actual, predicted):

    denominator = abs(actual) + abs(predicted)

    if denominator == 0:
        return 0.0

    return 200 * abs(
        actual - predicted
    ) / denominator


def evaluate_candidate_models(panel, held_out):

    results = []

    origins = pd.date_range(
        "2014-01-01",
        "2024-01-01",
        freq="YS"
    )

    for ticker, company in panel.groupby("Ticker"):

        print(f"Evaluating {ticker}...")

        company = company.sort_values(
            "Observation_Date"
        )

        sector = company["Sector"].iloc[0]

        for origin in origins:

            history = company[
                (
                    company["Observation_Date"]
                    <= origin
                )
                & (
                    company["Income_Filing_Date"]
                    < origin
                )
            ].copy()

            current = history[
                history["Observation_Date"] == origin
            ]

            if current.empty:
                continue

            current = current.iloc[-1]

            forecasts = generate_forecasts(
                history,
                horizon_years=5
            )

            if forecasts.empty:
                continue

            scale = max(
                history[TARGET].abs().median(),
                1.0
            )

            for horizon in HORIZONS:

                realization = (
                    origin
                    + pd.DateOffset(years=horizon)
                )

                if realization > EVALUATION_END:
                    continue

                actual = company[
                    company["Observation_Date"]
                    == realization
                ]

                if actual.empty:
                    continue

                actual = actual.iloc[-1]

                expected_period = (
                    current["Income_Period_End"]
                    + pd.DateOffset(years=horizon)
                )

                period_gap = abs(
                    (
                        actual["Income_Period_End"]
                        - expected_period
                    ).days
                )

                if period_gap > 15:
                    continue

                candidates = forecasts[
                    forecasts["Horizon_Years"]
                    == horizon
                ]

                for _, row in candidates.iterrows():

                    prediction = row["Forecast_Income"]

                    realized_income = actual[TARGET]

                    error = prediction - realized_income

                    results.append({
                        "Ticker": ticker,
                        "Sector": sector,

                        "Forecast_Date": origin,

                        "Realization_Date":
                            realization,

                        "Actual_Filing_Date":
                            actual["Income_Filing_Date"],

                        "Horizon_Years": horizon,

                        "Method": row["Method"],

                        "Starting_Income":
                            current[TARGET],

                        "Forecast_Income": prediction,

                        "Actual_Income":
                            realized_income,

                        "Error": error,

                        "Normalized_Absolute_Error":
                            abs(error) / scale,

                        "SMAPE": smape(
                            realized_income,
                            prediction
                        ),

                        "Scale": scale,

                        "Held_Out_Company":
                            ticker in held_out,
                    })

    return pd.DataFrame(results)


def select_weights(
    evaluations,
    ticker,
    sector,
    date,
    horizon,
    methods,
    held_out_company=False
):

    date = pd.Timestamp(date)
    methods = list(dict.fromkeys(methods))

    if not methods:
        raise ValueError("No candidate forecasting models.")

    equal_weights = pd.Series(
        1.0 / len(methods),
        index=methods
    )

    available = evaluations[
        (evaluations["Realization_Date"] < date)
        & (evaluations["Actual_Filing_Date"] < date)
        & (evaluations["Horizon_Years"] == horizon)
        & (~evaluations["Held_Out_Company"])
        & (evaluations["Method"].isin(methods))
    ].copy()

    available = available[
        np.isfinite(
            available["Normalized_Absolute_Error"]
        )
    ]

    if available.empty:
        return equal_weights.to_dict(), "Equal_Weight_Fallback"

    def estimate_scope_weights(history, minimum):

        if history.empty:
            return None, 0

        keys = ["Ticker", "Forecast_Date"]

        counts = history.groupby(keys)[
            "Method"
        ].transform("nunique")

        history = history[
            counts == len(methods)
        ].copy()

        cases = history[keys].drop_duplicates().shape[0]

        if cases < minimum:
            return None, cases

        age_years = (
            date - history["Realization_Date"]
        ).dt.days / 365.25

        history["Recency_Weight"] = np.exp(
            -np.log(2) * age_years / 3.0
        )

        errors = {}

        for method in methods:

            subset = history[
                history["Method"] == method
            ]

            if subset.empty:
                return None, cases

            values = subset[
                "Normalized_Absolute_Error"
            ].to_numpy(dtype=float)

            recency = subset[
                "Recency_Weight"
            ].to_numpy(dtype=float)

            errors[method] = np.average(
                values,
                weights=recency
            )

        errors = pd.Series(errors)

        scores = 1.0 / errors.clip(lower=0.05)

        weights = scores / scores.sum()

        return weights, cases

    final_weights = equal_weights.copy()

    sources = []

    global_weights, global_cases = estimate_scope_weights(
        available,
        MIN_GLOBAL_CASES
    )

    if global_weights is not None:

        strength = global_cases / (global_cases + 60)

        final_weights = (
            strength * global_weights
            + (1 - strength) * final_weights
        )

        sources.append("Global")

    sector_history = available[
        available["Sector"] == sector
    ]

    sector_weights, sector_cases = estimate_scope_weights(
        sector_history,
        MIN_SECTOR_CASES
    )

    if sector_weights is not None:

        strength = sector_cases / (sector_cases + 30)

        final_weights = (
            strength * sector_weights
            + (1 - strength) * final_weights
        )

        sources.append("Sector")

    if not held_out_company:

        company_history = available[
            available["Ticker"] == ticker
        ]

        company_weights, company_cases = estimate_scope_weights(
            company_history,
            MIN_COMPANY_CASES
        )

        if company_weights is not None:

            strength = company_cases / (company_cases + 8)

            final_weights = (
                strength * company_weights
                + (1 - strength) * final_weights
            )

            sources.append("Company")

    if not sources:
        return equal_weights.to_dict(), "Equal_Weight_Fallback"

    # Regularize weights toward equal weighting to
    # reduce sensitivity to limited historical samples.

    final_weights = (
        0.90 * final_weights
        + 0.10 * equal_weights
    )

    final_weights = final_weights.clip(lower=0)

    final_weights = (
        final_weights / final_weights.sum()
    )

    assert np.isfinite(final_weights).all()
    assert (final_weights >= 0).all()
    assert np.isclose(final_weights.sum(), 1.0)

    return (
        final_weights.to_dict(),
        "+".join(sources)
    )



def evaluate_orchestration(evaluations):

    results = []

    groups = evaluations.groupby([
        "Ticker",
        "Forecast_Date",
        "Horizon_Years"
    ])

    for (ticker, date, horizon), group in groups:

        first = group.iloc[0]

        methods = group["Method"].tolist()

        weights, source = select_weights(
            evaluations,
            ticker,
            first["Sector"],
            date,
            horizon,
            methods,
            bool(first["Held_Out_Company"])
        )

        predictions = group.set_index(
            "Method"
        )["Forecast_Income"]

        selected = max(
            weights,
            key=weights.get
        )

        ensemble = sum(
            predictions[method] * weight
            for method, weight in weights.items()
        )

        alternatives = {
            "Intelligent_Selection":
                predictions[selected],

            "Intelligent_Ensemble":
                ensemble,

            "Equal_Weight_Ensemble":
                predictions.mean(),
        }

        actual = first["Actual_Income"]

        for method, prediction in alternatives.items():

            record = first.to_dict()

            record.update({
                "Method": method,

                "Forecast_Income": prediction,

                "Error": prediction - actual,

                "Normalized_Absolute_Error":
                    abs(prediction - actual)
                    / first["Scale"],

                "SMAPE": smape(actual, prediction),

                "Selection_Source": source,

                "Selected_Model": selected,
            })

            results.append(record)

    return pd.DataFrame(results)


def summarize(results, group_columns):

    return (
        results.groupby(group_columns)
        .agg(
            Observations=("SMAPE", "count"),

            Mean_SMAPE=("SMAPE", "mean"),

            Median_SMAPE=("SMAPE", "median"),

            Mean_Normalized_Error=(
                "Normalized_Absolute_Error",
                "mean"
            ),

            RMSE_Billions=(
                "Error",
                lambda x: np.sqrt(
                    np.mean(x ** 2)
                ) / 1e9
            )
        )
        .reset_index()
    )


def evaluate_uncertainty(results):

    rows = []

    ensemble = results[
        results["Method"] == "Intelligent_Ensemble"
    ].copy()

    nominal_coverage = 0.90

    for _, current in ensemble.iterrows():

        historical = ensemble[
            (
                ensemble["Realization_Date"]
                < current["Forecast_Date"]
            )
            & (
                ensemble["Actual_Filing_Date"]
                < current["Forecast_Date"]
            )
            & (
                ensemble["Horizon_Years"]
                == current["Horizon_Years"]
            )
            & (~ensemble["Held_Out_Company"])
        ].copy()

        historical = historical[
            np.isfinite(
                historical["Normalized_Absolute_Error"]
            )
        ]

        sector_history = historical[
            historical["Sector"] == current["Sector"]
        ]

        if len(sector_history) >= 50:

            calibration = sector_history
            source = "Sector"

        elif len(historical) >= 30:

            calibration = historical
            source = "Global"

        else:

            continue

        scores = np.sort(
            calibration[
                "Normalized_Absolute_Error"
            ].to_numpy(dtype=float)
        )

        n = len(scores)

        rank = int(
            np.ceil(
                (n + 1) * nominal_coverage
            )
        )

        if rank > n:
            continue

        calibrated_quantile = scores[rank - 1]

        radius = (
            calibrated_quantile * current["Scale"]
        )

        lower = current["Forecast_Income"] - radius
        upper = current["Forecast_Income"] + radius

        assert lower <= upper

        rows.append({
            "Ticker": current["Ticker"],
            "Sector": current["Sector"],
            "Forecast_Date": current["Forecast_Date"],
            "Horizon_Years": current["Horizon_Years"],
            "Forecast_Income": current["Forecast_Income"],
            "Actual_Income": current["Actual_Income"],
            "Lower_Bound": lower,
            "Upper_Bound": upper,
            "Covered": (
                lower <= current["Actual_Income"] <= upper
            ),
            "Interval_Width": upper - lower,
            "Normalized_Interval_Width": (
                (upper - lower) / current["Scale"]
            ),
            "Nominal_Coverage": nominal_coverage,
            "Calibration_Observations": n,
            "Calibration_Source": source,
            "Held_Out_Company": current["Held_Out_Company"],
            "Temporal_Test": (
                current["Forecast_Date"] >= DEVELOPMENT_END
            ),
        })

    return pd.DataFrame(rows)



if __name__ == "__main__":

    panel = load_panel()

    held_out = split_companies(panel)

    print("\nHELD-OUT COMPANIES")
    print(sorted(held_out))

    candidates = evaluate_candidate_models(
        panel,
        held_out
    )

    if candidates.empty:
        raise RuntimeError("No evaluations generated.")

    assert (
        candidates["Actual_Filing_Date"]
        < candidates["Realization_Date"]
    ).all()

    orchestration = evaluate_orchestration(
        candidates
    )

    combined = pd.concat(
        [candidates, orchestration],
        ignore_index=True
    )

    # Final temporal evaluation subset.
    test = combined[
        combined["Forecast_Date"]
        >= DEVELOPMENT_END
    ].copy()

    summary = summarize(
        test,
        ["Method", "Horizon_Years"]
    )

    unseen = summarize(
        test[test["Held_Out_Company"]],
        ["Method", "Horizon_Years"]
    )

    sector_summary = summarize(
        test,
        ["Sector", "Method", "Horizon_Years"]
    )

    company_summary = summarize(
        test,
        ["Ticker", "Method", "Horizon_Years"]
    )

    uncertainty = evaluate_uncertainty(
        combined
    )

    print("\nVALIDATION SUMMARY")

    print("Companies:", candidates["Ticker"].nunique())
    print("Held-out companies:", len(held_out))
    print("Candidate evaluations:", len(candidates))
    print("Orchestration evaluations:", len(orchestration))

    print("\nTEMPORAL TEST PERFORMANCE")

    print(
        summary.sort_values([
            "Horizon_Years",
            "Mean_Normalized_Error"
        ]).round(4).to_string(index=False)
    )

    print("\nHELD-OUT COMPANY PERFORMANCE")

    print(
        unseen.sort_values([
            "Horizon_Years",
            "Mean_Normalized_Error"
        ]).round(4).to_string(index=False)
    )

    print("\nMODEL SELECTION SOURCES")

    print(
        orchestration[
            orchestration["Method"]
            == "Intelligent_Selection"
        ]["Selection_Source"].value_counts()
    )

    if not uncertainty.empty:

        print("\nEMPIRICAL INTERVAL COVERAGE")

        print(
            uncertainty.groupby("Horizon_Years")
            .agg(
                Observations=("Covered", "count"),
                Coverage=("Covered", "mean")
            )
            .round(4)
            .to_string()
        )

    combined.to_csv(
        OUTPUT_DIR / "v2_forecast_evaluations.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "v2_forecast_performance.csv",
        index=False
    )

    unseen.to_csv(
        OUTPUT_DIR / "v2_unseen_company_performance.csv",
        index=False
    )

    sector_summary.to_csv(
        OUTPUT_DIR / "v2_sector_forecast_performance.csv",
        index=False
    )

    company_summary.to_csv(
        OUTPUT_DIR / "v2_company_forecast_performance.csv",
        index=False
    )

    uncertainty.to_csv(
        OUTPUT_DIR / "v2_forecast_uncertainty.csv",
        index=False
    )

    print("\nUnified forecast validation completed.")