"""
IntrinsicIQ V2 - Integrated Adaptive Valuation Intelligence

Combines:
- Multi-model earnings forecasting
- Historically informed forecast weighting
- Company-specific cost of equity
- Residual income valuation
- Forecast uncertainty and reliability assessment
"""

from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

from src.data.cost_of_equity import (
    estimate_adaptive_cost_of_equity,
)

from src.data.market_cap import calculate_market_cap
from src.data.market_history import fetch_market_history
from src.data.risk_free_rate import fetch_risk_free_rates

from src.intelligence.forecast_library import (
    generate_forecasts,
)

from src.evaluation.forecast_validation import (
    select_weights,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results"

DEFAULT_RETENTION = 0.40
DEFAULT_TERMINAL_GROWTH = 0.025
DEFAULT_ERP = 0.05

FORECAST_YEARS = 5


# ============================================================
# 1. LOAD HISTORICAL FINANCIAL INTELLIGENCE
# ============================================================

@lru_cache(maxsize=1)
def load_financial_panel():

    return pd.read_csv(
        OUTPUT_DIR / "v2_financial_panel.csv",
        parse_dates=[
            "Observation_Date",
            "Income_Period_End",
            "Income_Filing_Date",
            "Equity_Filing_Date",
        ]
    )


@lru_cache(maxsize=1)
def load_forecast_evaluations():

    evaluations = pd.read_csv(
        OUTPUT_DIR / "v2_forecast_evaluations.csv",
        parse_dates=[
            "Forecast_Date",
            "Realization_Date",
            "Actual_Filing_Date",
        ]
    )

    return evaluations


def get_company_history(ticker, as_of_date):

    from src.data.point_in_time import (
        build_financial_snapshot,
    )

    from src.data.financial_panel import (
        enrich_financial_drivers,
    )

    panel = load_financial_panel()

    as_of_date = pd.Timestamp(as_of_date)

    history = panel[
        (panel["Ticker"] == ticker)
        & (panel["Observation_Date"] <= as_of_date)
        & (panel["Income_Filing_Date"] < as_of_date)
        & (panel["Equity_Filing_Date"] < as_of_date)
    ].copy()

    if history.empty:
        return history

    history = history.sort_values("Observation_Date")

    sector = history["Sector"].iloc[-1]

    snapshot = build_financial_snapshot(
        ticker,
        as_of_date
    )

    if snapshot is None:
        return history

    snapshot["Sector"] = sector

    latest = history.iloc[-1]

    same_information = (
        snapshot["Income_Period_End"]
        == latest["Income_Period_End"]
        and snapshot["Income_Filing_Date"]
        == latest["Income_Filing_Date"]
        and snapshot["Equity_Filing_Date"]
        == latest["Equity_Filing_Date"]
        and np.isclose(
            snapshot["TTM_Net_Income"],
            latest["TTM_Net_Income"]
        )
        and np.isclose(
            snapshot["Book_Equity"],
            latest["Book_Equity"]
        )
    )

    if same_information:
        return history

    current = pd.DataFrame([snapshot])

    current = enrich_financial_drivers(current)

    history = pd.concat(
        [history, current],
        ignore_index=True
    )

    history = (
        history.sort_values("Observation_Date")
        .drop_duplicates(
            "Income_Period_End",
            keep="last"
        )
        .reset_index(drop=True)
    )

    assert (
        history["Income_Filing_Date"] < as_of_date
    ).all()

    assert (
        history["Equity_Filing_Date"] < as_of_date
    ).all()

    assert (
        history["Observation_Date"] <= as_of_date
    ).all()

    return history



# ============================================================
# 2. INTELLIGENT EARNINGS FORECASTING
# ============================================================

def generate_intelligent_forecast(
    ticker,
    as_of_date,
    forecast_years=FORECAST_YEARS
):

    as_of_date = pd.Timestamp(as_of_date)

    history = get_company_history(
        ticker,
        as_of_date
    )

    if history.empty:
        return None

    current = history.iloc[-1]

    financial_age = (
        as_of_date - current["Income_Period_End"]
    ).days

    if not 0 <= financial_age <= 180:
        return None

    candidates = generate_forecasts(
        history,
        horizon_years=forecast_years
    )

    if candidates.empty:
        return None

    evaluations = load_forecast_evaluations()

    sector = current["Sector"]

    held_out_tickers = set(
        evaluations.loc[
            evaluations["Held_Out_Company"] == True,
            "Ticker"
        ]
    )

    held_out_company = ticker in held_out_tickers

    results = []

    for year in range(1, forecast_years + 1):

        group = candidates[
            candidates["Horizon_Years"] == year
        ].copy()

        if group.empty:
            return None

        methods = group["Method"].tolist()

        weights, source = select_weights(
            evaluations,
            ticker,
            sector,
            as_of_date,
            year,
            methods,
            held_out_company
        )

        group["Weight"] = (
            group["Method"].map(weights)
        )

        assert group["Weight"].notna().all()

        assert np.isclose(
            group["Weight"].sum(),
            1.0
        )

        prediction = float(
            (
                group["Forecast_Income"]
                * group["Weight"]
            ).sum()
        )

        # Measure disagreement across all eligible models,
        # independently of their selection weights.
        dispersion = float(
            group["Forecast_Income"].std(ddof=0)
        )

        selected_model = max(
            weights,
            key=weights.get
        )

        results.append({
            "Year": year,
            "Forecast_Earnings": prediction,
            "Forecast_Dispersion": dispersion,
            "Minimum_Candidate_Forecast":
                group["Forecast_Income"].min(),
            "Maximum_Candidate_Forecast":
                group["Forecast_Income"].max(),
            "Selected_Model": selected_model,
            "Selection_Source": source,
            "Candidate_Models": len(group),
        })

    forecasts = pd.DataFrame(results)

    assert np.isfinite(
        forecasts["Forecast_Earnings"]
    ).all()

    return {
        "Ticker": ticker,
        "Sector": sector,
        "Observation_Date": as_of_date,

        "Current_Book_Equity":
            float(current["Book_Equity"]),

        "Current_TTM_Income":
            float(current["TTM_Net_Income"]),

        "Current_ROE":
            float(current["ROE"]),

        "Income_Filing_Date":
            current["Income_Filing_Date"],

        "Equity_Filing_Date":
            current["Equity_Filing_Date"],

        "Income_Period_End":
            current["Income_Period_End"],

        "Forecasts": forecasts,

        "Held_Out_Company":
            held_out_company,
    }


# ============================================================
# 3. RESIDUAL INCOME VALUATION
# ============================================================

def adaptive_residual_income_valuation(
    book_equity,
    earnings_forecasts,
    cost_of_equity,
    retention_ratio=DEFAULT_RETENTION,
    terminal_growth=DEFAULT_TERMINAL_GROWTH,
    profitability_persistence=0.25,
    transition_years=5
):

    if not np.isfinite([
        book_equity,
        cost_of_equity,
        terminal_growth
    ]).all():
        return None

    if book_equity <= 0:
        return None

    if cost_of_equity <= terminal_growth:
        return None

    if terminal_growth < 0:
        return None

    if not 0 <= retention_ratio <= 1:
        raise ValueError("Invalid retention ratio.")

    if earnings_forecasts.empty:
        return None

    earnings_forecasts = earnings_forecasts.sort_values(
        "Year"
    )

    forecast_years = len(earnings_forecasts)

    if earnings_forecasts["Year"].tolist() != list(
        range(1, forecast_years + 1)
    ):
        return None

    current_book = book_equity

    pv_residual_income = 0.0

    records = []

    for _, row in earnings_forecasts.iterrows():

        year = int(row["Year"])

        earnings = float(
            row["Forecast_Earnings"]
        )

        if not np.isfinite(earnings):
            return None

        equity_charge = (
            cost_of_equity * current_book
        )

        residual_income = (
            earnings - equity_charge
        )

        discounted_ri = (
            residual_income
            / (1 + cost_of_equity) ** year
        )

        pv_residual_income += discounted_ri

        retained_income = (
            retention_ratio * earnings
            if earnings > 0
            else earnings
        )

        ending_book = (
            current_book + retained_income
        )

        if ending_book <= 0:
            return None

        records.append({
            "Year": year,
            "Beginning_Book_Equity": current_book,
            "Forecast_Earnings": earnings,
            "Equity_Charge": equity_charge,
            "Residual_Income": residual_income,
            "Discounted_Residual_Income": discounted_ri,
            "Ending_Book_Equity": ending_book,
            "Forecast_ROE": earnings / current_book,
        })

        current_book = ending_book


    # Transition from explicit earnings forecasts
    # toward sustainable long-run profitability.

    if not 0 <= profitability_persistence <= 1:
        raise ValueError("Invalid profitability persistence.")

    if not isinstance(transition_years, int) or transition_years < 1:
        raise ValueError("Invalid transition period.")

    starting_roe = (
        records[-1]["Forecast_Earnings"]
        / records[-1]["Beginning_Book_Equity"]
    )

    # Preserve part of the company's competitive advantage
    # without extrapolating unusually high ROE indefinitely.

    sustainable_roe = (
        cost_of_equity
        + profitability_persistence * (
            starting_roe - cost_of_equity
        )
    )

    sustainable_roe = max(
        sustainable_roe,
        terminal_growth + 0.005
    )

    if not np.isfinite(sustainable_roe):
        return None

    for step in range(1, transition_years + 1):

        year = forecast_years + step

        transition_weight = step / transition_years

        projected_roe = (
            (1 - transition_weight) * starting_roe
            + transition_weight * sustainable_roe
        )

        earnings = projected_roe * current_book

        equity_charge = cost_of_equity * current_book

        residual_income = earnings - equity_charge

        discounted_ri = (
            residual_income
            / (1 + cost_of_equity) ** year
        )

        pv_residual_income += discounted_ri

        sustainable_retention = (
            terminal_growth / sustainable_roe
        )

        transition_retention = (
            (1 - transition_weight) * retention_ratio
            + transition_weight * sustainable_retention
        )

        retained_income = (
            transition_retention * earnings
            if earnings > 0
            else earnings
        )

        ending_book = current_book + retained_income

        if ending_book <= 0:
            return None

        records.append({
            "Year": year,
            "Beginning_Book_Equity": current_book,
            "Forecast_Earnings": earnings,
            "Equity_Charge": equity_charge,
            "Residual_Income": residual_income,
            "Discounted_Residual_Income": discounted_ri,
            "Ending_Book_Equity": ending_book,
            "Forecast_ROE": projected_roe,
        })

        current_book = ending_book

    terminal_roe = sustainable_roe

    terminal_retention = (
        terminal_growth / terminal_roe
    )

    if not 0 <= terminal_retention <= 1:
        return None

    terminal_income = terminal_roe * current_book

    terminal_ri = (
        terminal_income
        - cost_of_equity * current_book
    )

    terminal_value = (
        terminal_ri
        / (cost_of_equity - terminal_growth)
    )

    pv_terminal_value = (
        terminal_value
        / (1 + cost_of_equity)
        ** (forecast_years + transition_years)
    )

    intrinsic_value = (
        book_equity
        + pv_residual_income
        + pv_terminal_value
    )

    if (
        not np.isfinite(intrinsic_value)
        or intrinsic_value <= 0
    ):
        return None

    return {
        "Intrinsic_Value": intrinsic_value,
        "PV_Residual_Income": pv_residual_income,
        "PV_Terminal_Value": pv_terminal_value,
        "Terminal_ROE": terminal_roe,
        "Terminal_Retention_Ratio": terminal_retention,
        "Cost_of_Equity": cost_of_equity,
        "Terminal_Growth": terminal_growth,
        "Forecasts": pd.DataFrame(records),
    }


# ============================================================
# 4. HISTORICAL FORECAST RELIABILITY
# ============================================================

def estimate_forecast_reliability(
    ticker,
    sector,
    as_of_date,
    held_out_company=False
):

    evaluations = load_forecast_evaluations()

    as_of_date = pd.Timestamp(as_of_date)

    history = evaluations[
        (evaluations["Method"] == "Intelligent_Ensemble")
        & (evaluations["Realization_Date"] < as_of_date)
        & (evaluations["Actual_Filing_Date"] < as_of_date)
        & (evaluations["Horizon_Years"] == 1)
        & (~evaluations["Held_Out_Company"])
    ].copy()

    company_history = history[
        history["Ticker"] == ticker
    ]

    sector_history = history[
        history["Sector"] == sector
    ]

    if (
        not held_out_company
        and len(company_history) >= 5
    ):

        selected = company_history
        source = "Company"

    elif len(sector_history) >= 15:

        selected = sector_history
        source = "Sector"

    elif len(history) >= 30:

        selected = history
        source = "Global"

    else:

        return {
            "Historical_Forecast_SMAPE": np.nan,
            "Reliability_Source": "Insufficient_Evidence",
            "Reliability_Observations": 0,
        }

    return {
        "Historical_Forecast_SMAPE":
            float(selected["SMAPE"].mean()),

        "Reliability_Source": source,

        "Reliability_Observations":
            len(selected),
    }


# ============================================================
# 5. INTEGRATED VALUATION ENGINE
# ============================================================


@lru_cache(maxsize=128)
def load_distribution_records(ticker):

    from src.data.historical_fundamentals import (
        fetch_company_facts,
        extract_financial_metric,
    )

    facts = fetch_company_facts(ticker)

    tags = [
        "PaymentsOfDividends",
        "PaymentsOfDividendsCommonStock",
        "PaymentsForRepurchaseOfCommonStock",
        "ProceedsFromIssuanceOfCommonStock",
    ]

    return {
        tag: extract_financial_metric(facts, tag)
        for tag in tags
    }


def estimate_company_retention(
    ticker,
    as_of_date,
    fallback=DEFAULT_RETENTION
):

    as_of_date = pd.Timestamp(as_of_date)

    history = get_company_history(
        ticker, as_of_date
    )

    default = {
        "Retention_Ratio": fallback,
        "Retention_Source": "Default_Assumption",
        "Retention_Observations": 0,
    }

    if history.empty:
        return default

    distributions = load_distribution_records(ticker)

    def annual_records(tag):

        df = distributions[tag]

        if df.empty or "start" not in df.columns:
            return pd.DataFrame()

        df = df[
            (df["filed"] < as_of_date)
            & (df["end"] < as_of_date)
        ].copy()

        df["Duration"] = (
            df["end"] - df["start"]
        ).dt.days

        df = df[
            df["Duration"].between(350, 380)
            & (df["form"] == "10-K")
        ]

        return (
            df.sort_values("filed")
            .drop_duplicates(
                ["start", "end"],
                keep="last"
            )
            .sort_values("end")
        )

    dividends_total = annual_records(
        "PaymentsOfDividends"
    )

    dividends_common = annual_records(
        "PaymentsOfDividendsCommonStock"
    )

    repurchases = annual_records(
        "PaymentsForRepurchaseOfCommonStock"
    )

    issuance = annual_records(
        "ProceedsFromIssuanceOfCommonStock"
    )

    def matched_value(df, period):

        if df.empty:
            return None

        matched = df[df["end"] == period]

        if matched.empty:
            return None

        value = float(matched.iloc[-1]["val"])

        return value if np.isfinite(value) else None

    periods = set()

    for df in [
        dividends_total,
        dividends_common,
        repurchases
    ]:

        if not df.empty:
            periods.update(df["end"].tolist())

    periods = sorted(
        period for period in periods
        if period >= as_of_date - pd.DateOffset(years=6)
    )[-5:]

    ratios = []

    for period in periods:

        income_records = history[
            history["Income_Period_End"] == period
        ]

        if income_records.empty:
            continue

        income = float(
            income_records.iloc[-1]["TTM_Net_Income"]
        )

        if not np.isfinite(income) or income <= 0:
            continue

        dividends = matched_value(
            dividends_total, period
        )

        if dividends is None:

            dividends = matched_value(
                dividends_common, period
            )

        buybacks = matched_value(
            repurchases, period
        )

        issued = matched_value(
            issuance, period
        )

        # Require observed dividends and repurchases.
        # Missing records are not assumed to be zero.

        if dividends is None or buybacks is None:
            continue

        if dividends < 0 or buybacks < 0:
            continue

        # Missing issuance is not assumed to be zero.
        # Use gross distributions when issuance is absent.

        net_distributions = dividends + buybacks

        if issued is not None and issued >= 0:
            net_distributions -= issued

        retention = (
            1 - net_distributions / income
        )

        if np.isfinite(retention):
            ratios.append(retention)

    if len(ratios) < 2:
        return default

    raw_retention = float(np.median(ratios))

    return {
        "Retention_Ratio": float(
            np.clip(raw_retention, 0, 1)
        ),
        "Retention_Source": "Historical_Distributions",
        "Retention_Observations": len(ratios),
        "Raw_Retention_Ratio": raw_retention,
    }



def estimate_earnings_uncertainty(
    ticker,
    sector,
    as_of_date,
    forecasts,
    history
):

    evaluations = load_forecast_evaluations()

    as_of_date = pd.Timestamp(as_of_date)

    available = evaluations[
        (evaluations["Method"] == "Intelligent_Ensemble")
        & (evaluations["Realization_Date"] < as_of_date)
        & (evaluations["Actual_Filing_Date"] < as_of_date)
        & (~evaluations["Held_Out_Company"])
    ].copy()

    history = (
        history.sort_values("Observation_Date")
        .drop_duplicates("Income_Period_End", keep="last")
        .tail(20)
    )

    scale = max(
        float(history["TTM_Net_Income"].abs().median()),
        1.0
    )

    output = forecasts.copy()

    output["Lower_Earnings"] = np.nan
    output["Upper_Earnings"] = np.nan
    output["Calibration_Source"] = "Insufficient_Evidence"
    output["Calibration_Observations"] = 0

    for index, row in output.iterrows():

        horizon = int(row["Year"])

        historical = available[
            available["Horizon_Years"] == horizon
        ].copy()

        historical = historical[
            np.isfinite(
                historical["Normalized_Absolute_Error"]
            )
        ]

        sector_history = historical[
            historical["Sector"] == sector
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
            calibration["Normalized_Absolute_Error"]
            .to_numpy(dtype=float)
        )

        n = len(scores)

        rank = int(np.ceil((n + 1) * 0.90))

        if rank > n:
            continue

        radius = scores[rank - 1] * scale

        prediction = float(row["Forecast_Earnings"])

        output.loc[index, "Lower_Earnings"] = (
            prediction - radius
        )

        output.loc[index, "Upper_Earnings"] = (
            prediction + radius
        )

        output.loc[index, "Calibration_Source"] = source

        output.loc[index, "Calibration_Observations"] = n

    return output


def calculate_valuation_range(
    book_equity,
    forecasts,
    cost_of_equity,
    retention_ratio,
    terminal_growth
):

    output = {
        "Downside_Intrinsic_Value": np.nan,
        "Upside_Intrinsic_Value": np.nan,
        "Valuation_Range_Width": np.nan,
        "Valuation_Range_Status": "Insufficient_Evidence",
    }

    required = ["Lower_Earnings", "Upper_Earnings"]

    if not np.isfinite(
        forecasts[required].to_numpy(dtype=float)
    ).all():
        return output

    values = {}

    for scenario, column in [
        ("Downside", "Lower_Earnings"),
        ("Upside", "Upper_Earnings"),
    ]:

        scenario_forecasts = forecasts.copy()

        scenario_forecasts["Forecast_Earnings"] = (
            scenario_forecasts[column]
        )

        result = adaptive_residual_income_valuation(
            book_equity,
            scenario_forecasts,
            cost_of_equity,
            retention_ratio=retention_ratio,
            terminal_growth=terminal_growth
        )

        if result is None:

            output["Valuation_Range_Status"] = (
                "Economically_Infeasible_Scenario"
            )

            return output

        values[scenario] = result["Intrinsic_Value"]

    if values["Downside"] > values["Upside"]:

        output["Valuation_Range_Status"] = (
            "Nonmonotonic_Scenarios"
        )

        return output

    output.update({
        "Downside_Intrinsic_Value": values["Downside"],
        "Upside_Intrinsic_Value": values["Upside"],
        "Valuation_Range_Width": (
            values["Upside"] - values["Downside"]
        ),
        "Valuation_Range_Status": "Available",
    })

    return output



@lru_cache(maxsize=128)
def load_cash_flow_records(ticker):

    from src.data.historical_fundamentals import (
        fetch_company_facts,
        extract_financial_metric,
    )

    facts = fetch_company_facts(ticker)

    tags = [
        "NetCashProvidedByUsedInOperatingActivities",
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ]

    return {
        tag: extract_financial_metric(facts, tag)
        for tag in tags
    }


def build_cash_flow_history(ticker, as_of_date):

    from src.data.point_in_time import (
        trailing_income_details,
    )

    as_of_date = pd.Timestamp(as_of_date)

    records = load_cash_flow_records(ticker)

    operating = records[
        "NetCashProvidedByUsedInOperatingActivities"
    ]

    if operating.empty:
        return pd.DataFrame()

    dates = [
        as_of_date - pd.DateOffset(months=3 * i)
        for i in range(21)
    ]

    rows = []

    for date in sorted(dates):

        ocf = trailing_income_details(
            operating, date
        )

        if ocf is None:
            continue

        period = ocf["Income_Period_End"]

        if not 0 <= (date - period).days <= 180:
            continue

        capex = None
        capex_tag = None

        for tag in [
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets",
        ]:

            data = records[tag]

            if data.empty:
                continue

            candidate = trailing_income_details(
                data,
                date,
                period_end=period
            )

            if candidate is None:
                continue

            if candidate["Income_Period_End"] != period:
                continue

            if candidate["TTM_Net_Income"] < 0:
                continue

            capex = candidate
            capex_tag = tag
            break

        if capex is None:
            continue

        operating_cash_flow = float(
            ocf["TTM_Net_Income"]
        )

        capital_expenditure = float(
            capex["TTM_Net_Income"]
        )

        free_cash_flow = (
            operating_cash_flow - capital_expenditure
        )

        filing_date = max(
            ocf["Income_Filing_Date"],
            capex["Income_Filing_Date"]
        )

        if filing_date >= date:
            continue

        if not np.isfinite(free_cash_flow):
            continue

        rows.append({
            "Observation_Date": date,
            "Period_End": period,
            "Filing_Date": filing_date,
            "Operating_Cash_Flow": operating_cash_flow,
            "Capital_Expenditure": capital_expenditure,
            "FCFE_Proxy": free_cash_flow,
            "Capex_Tag": capex_tag,
        })

    if not rows:
        return pd.DataFrame()

    history = pd.DataFrame(rows)

    return (
        history.sort_values("Observation_Date")
        .drop_duplicates("Period_End", keep="last")
        .sort_values("Period_End")
        .reset_index(drop=True)
    )


def cash_flow_equity_valuation(
    ticker,
    as_of_date,
    cost_of_equity,
    terminal_growth=DEFAULT_TERMINAL_GROWTH
):

    if not np.isfinite([
        cost_of_equity, terminal_growth
    ]).all():
        return None

    if not 0 <= terminal_growth < cost_of_equity:
        return None

    history = build_cash_flow_history(
        ticker, as_of_date
    )

    if len(history) < 8:
        return None

    latest = history.iloc[-1]

    age = (
        pd.Timestamp(as_of_date)
        - latest["Period_End"]
    ).days

    if not 0 <= age <= 180:
        return None

    values = history["FCFE_Proxy"]

    positive_fraction = float(
        (values > 0).mean()
    )

    if positive_fraction < 0.75:
        return None

    current_fcf = float(values.iloc[-1])

    normalized_fcf = float(
        values.tail(12).median()
    )

    if current_fcf <= 0 or normalized_fcf <= 0:
        return None

    base_fcf = (
        0.60 * current_fcf
        + 0.40 * normalized_fcf
    )

    growth_rates = []

    for _, row in history.iterrows():

        target = (
            row["Period_End"]
            - pd.DateOffset(years=1)
        )

        previous = history[
            (
                history["Period_End"] - target
            ).abs().dt.days <= 15
        ]

        if previous.empty:
            continue

        prior = float(
            previous.iloc[-1]["FCFE_Proxy"]
        )

        if prior > 0:

            growth_rates.append(
                row["FCFE_Proxy"] / prior - 1
            )

    if len(growth_rates) < 4:
        return None

    initial_growth = float(
        np.clip(
            np.median(growth_rates),
            -0.15,
            0.20
        )
    )

    def calculate_value(
        starting_fcf,
        growth_assumption,
        discount_rate,
        long_run_growth
    ):

        if discount_rate <= long_run_growth:
            return None

        cash_flow = starting_fcf
        pv_cash_flows = 0.0
        projections = []

        for year in range(1, 6):

            fade = 0.70 ** (year - 1)

            growth = (
                long_run_growth
                + fade * (
                    growth_assumption - long_run_growth
                )
            )

            cash_flow *= 1 + growth

            discounted = (
                cash_flow / (1 + discount_rate) ** year
            )

            pv_cash_flows += discounted

            projections.append({
                "Year": year,
                "Forecast_FCFE_Proxy": cash_flow,
                "Discounted_Cash_Flow": discounted,
            })

        terminal = (
            cash_flow * (1 + long_run_growth)
            / (discount_rate - long_run_growth)
        )

        pv_terminal = (
            terminal / (1 + discount_rate) ** 5
        )

        value = pv_cash_flows + pv_terminal

        if not np.isfinite(value) or value <= 0:
            return None

        return {
            "Intrinsic_Value": value,
            "PV_Cash_Flows": pv_cash_flows,
            "PV_Terminal_Value": pv_terminal,
            "Forecasts": pd.DataFrame(projections),
        }

    base = calculate_value(
        base_fcf,
        initial_growth,
        cost_of_equity,
        terminal_growth
    )

    if base is None:
        return None

    # Assumption sensitivity scenarios, not calibrated
    # statistical prediction intervals.

    downside = calculate_value(
        base_fcf * 0.80,
        max(initial_growth - 0.05, -0.20),
        cost_of_equity + 0.02,
        max(terminal_growth - 0.01, 0)
    )

    upside = calculate_value(
        base_fcf * 1.20,
        min(initial_growth + 0.05, 0.25),
        max(cost_of_equity - 0.01, 0.01),
        terminal_growth
    )

    base.update({
        "Valuation_Method": "FCFE_Proxy_DCF",
        "Cash_Flow_Filing_Date":
            history["Filing_Date"].max(),
        "Cash_Flow_Period_End":
            latest["Period_End"],
        "Cash_Flow_Observations": len(history),
        "Positive_Cash_Flow_Fraction":
            positive_fraction,
        "Base_FCFE_Proxy": base_fcf,
        "Initial_Cash_Flow_Growth": initial_growth,
        "Net_Borrowing_Assumption": 0.0,
        "Cost_of_Equity": cost_of_equity,
        "Terminal_Growth": terminal_growth,
        "Downside_Intrinsic_Value":
            downside["Intrinsic_Value"]
            if downside is not None else np.nan,
        "Upside_Intrinsic_Value":
            upside["Intrinsic_Value"]
            if upside is not None else np.nan,
        "Valuation_Range_Status":
            "Assumption_Sensitivity"
            if downside is not None and upside is not None
            else "Unavailable",
    })

    return base



def calculate_rim_sensitivity(
    book_equity,
    forecasts,
    cost_of_equity,
    retention_ratio,
    terminal_growth
):

    values = []

    for persistence in [0.0, 0.25, 0.50, 0.75]:

        for transition in [5, 10]:

            for rate_change in [-0.01, 0.0, 0.02]:

                for growth_change in [-0.01, 0.0, 0.01]:

                    rate = cost_of_equity + rate_change

                    growth = max(
                        terminal_growth + growth_change,
                        0.0
                    )

                    if rate <= growth + 0.01:
                        continue

                    result = adaptive_residual_income_valuation(
                        book_equity,
                        forecasts,
                        rate,
                        retention_ratio=retention_ratio,
                        terminal_growth=growth,
                        profitability_persistence=persistence,
                        transition_years=transition
                    )

                    if result is not None:

                        values.append(
                            result["Intrinsic_Value"]
                        )

    if len(values) < 10:

        return {
            "Downside_Intrinsic_Value": np.nan,
            "Upside_Intrinsic_Value": np.nan,
            "Valuation_Range_Width": np.nan,
            "Valuation_Range_Status": "Unavailable",
            "Sensitivity_Observations": len(values),
        }

    lower = float(min(values))
    upper = float(max(values))

    return {
        "Downside_Intrinsic_Value": lower,
        "Upside_Intrinsic_Value": upper,
        "Valuation_Range_Width": upper - lower,
        "Valuation_Range_Status": "Assumption_Sensitivity",
        "Sensitivity_Observations": len(values),
    }


def generate_adaptive_valuation(
    ticker,
    as_of_date,
    stock_data,
    benchmark_data,
    rate_data,
    equity_risk_premium=DEFAULT_ERP,
    retention_ratio=None,
    terminal_growth=DEFAULT_TERMINAL_GROWTH
):

    as_of_date = pd.Timestamp(as_of_date)

    intelligence = generate_intelligent_forecast(
        ticker,
        as_of_date
    )

    if intelligence is None:
        return None

    discount = estimate_adaptive_cost_of_equity(
        stock_data,
        benchmark_data,
        rate_data,
        as_of_date,
        equity_risk_premium=equity_risk_premium
    )

    if discount is None:
        return None

    market = calculate_market_cap(
        ticker,
        as_of_date,
        stock_data
    )

    if market is None:
        return None

    if retention_ratio is None:

        retention = estimate_company_retention(
            ticker, as_of_date
        )

        retention_ratio = retention["Retention_Ratio"]

    else:

        retention = {
            "Retention_Ratio": retention_ratio,
            "Retention_Source": "User_Assumption",
            "Retention_Observations": 0,
        }

    forecasts = intelligence["Forecasts"]

    valuation = adaptive_residual_income_valuation(
        intelligence["Current_Book_Equity"],
        forecasts,
        discount["Cost_of_Equity"],
        retention_ratio=retention_ratio,
        terminal_growth=terminal_growth
    )

    valuation_method = "Residual_Income"

    if valuation is None:

        if intelligence["Sector"] == "Financials":
            return None

        valuation = cash_flow_equity_valuation(
            ticker,
            as_of_date,
            discount["Cost_of_Equity"],
            terminal_growth
        )

        if valuation is None:
            return None

        valuation_method = "FCFE_Proxy_DCF"

    market_cap = float(market["Market_Cap"])

    if not np.isfinite(market_cap) or market_cap <= 0:
        return None

    intrinsic_value = valuation["Intrinsic_Value"]

    uncertainty_forecasts = estimate_earnings_uncertainty(
        ticker,
        intelligence["Sector"],
        as_of_date,
        forecasts,
        get_company_history(ticker, as_of_date)
    )

    if valuation_method == "FCFE_Proxy_DCF":

        valuation_range = {
            key: valuation[key]
            for key in [
                "Downside_Intrinsic_Value",
                "Upside_Intrinsic_Value",
                "Valuation_Range_Status",
            ]
        }

        valuation_range["Valuation_Range_Width"] = (
            valuation_range["Upside_Intrinsic_Value"]
            - valuation_range["Downside_Intrinsic_Value"]
        )

    else:

        valuation_range = calculate_valuation_range(
        intelligence["Current_Book_Equity"],
        uncertainty_forecasts,
        discount["Cost_of_Equity"],
        retention_ratio,
        terminal_growth
    )

    if valuation_range["Valuation_Range_Status"] == "Available":

        lower = valuation_range["Downside_Intrinsic_Value"]
        upper = valuation_range["Upside_Intrinsic_Value"]

        if not lower <= intrinsic_value <= upper:

            valuation_range["Valuation_Range_Status"] = (
                "Base_Outside_Scenario_Range"
            )

            for key in [
                "Downside_Intrinsic_Value",
                "Upside_Intrinsic_Value",
                "Valuation_Range_Width",
            ]:
                valuation_range[key] = np.nan


    earnings_range_status = valuation_range[
        "Valuation_Range_Status"
    ]

    if (
        valuation_method == "Residual_Income"
        and earnings_range_status != "Available"
    ):

        valuation_range = calculate_rim_sensitivity(
            intelligence["Current_Book_Equity"],
            forecasts,
            discount["Cost_of_Equity"],
            retention_ratio,
            terminal_growth
        )

        lower = valuation_range["Downside_Intrinsic_Value"]
        upper = valuation_range["Upside_Intrinsic_Value"]

        if np.isfinite([lower, upper]).all():

            lower = min(lower, intrinsic_value)
            upper = max(upper, intrinsic_value)

            valuation_range.update({
                "Downside_Intrinsic_Value": lower,
                "Upside_Intrinsic_Value": upper,
                "Valuation_Range_Width": upper - lower,
            })

    valuation_range["Earnings_Scenario_Status"] = (
        earnings_range_status
        if valuation_method == "Residual_Income"
        else "Not_Applicable"
    )

    reliability = estimate_forecast_reliability(
        ticker,
        intelligence["Sector"],
        as_of_date,
        intelligence["Held_Out_Company"]
    )

    year_one = forecasts.iloc[0]

    year_five = forecasts.iloc[-1]

    return {
        "Ticker": ticker,
        "Sector": intelligence["Sector"],
        "Observation_Date": as_of_date,

        "Book_Equity":
            intelligence["Current_Book_Equity"],

        "TTM_Net_Income":
            intelligence["Current_TTM_Income"],

        "Historical_ROE":
            intelligence["Current_ROE"],

        "Market_Cap": market_cap,

        "Intrinsic_Value": intrinsic_value,

        "Valuation_Gap":
            intrinsic_value / market_cap - 1,

        "Valuation_Gap_Pct":
            100 * (intrinsic_value / market_cap - 1),

        "Forecast_Earnings_1Y":
            year_one["Forecast_Earnings"],

        "Forecast_Earnings_5Y":
            year_five["Forecast_Earnings"],

        "Forecast_Dispersion_1Y":
            year_one["Forecast_Dispersion"],

        "Forecast_Dispersion_5Y":
            year_five["Forecast_Dispersion"],

        "Forecast_Method": "Intelligent_Ensemble",

        "Valuation_Method": valuation_method,

        "Cash_Flow_Filing_Date":
            valuation.get("Cash_Flow_Filing_Date", pd.NaT),

        "Cash_Flow_Observations":
            valuation.get("Cash_Flow_Observations", 0),

        "Net_Borrowing_Assumption":
            valuation.get("Net_Borrowing_Assumption", np.nan),

        "Selected_Model_1Y":
            year_one["Selected_Model"],

        "Selection_Source_1Y":
            year_one["Selection_Source"],

        "Selection_Source_5Y":
            year_five["Selection_Source"],

        "Persistence_Fallback_Years":
            int(
                (
                    forecasts["Selection_Source"]
                    == "Equal_Weight_Fallback"
                ).sum()
            ),

        "Raw_Beta": discount["Raw_Beta"],

        "Adjusted_Beta": discount["Adjusted_Beta"],

        "Cost_of_Equity":
            valuation["Cost_of_Equity"],

        "Terminal_Growth":
            valuation["Terminal_Growth"],

        "Terminal_ROE":
            valuation.get("Terminal_ROE", np.nan),

        "Terminal_Retention_Ratio":
            valuation.get("Terminal_Retention_Ratio", np.nan),

        "PV_Residual_Income":
            valuation.get("PV_Residual_Income", np.nan),

        "PV_Terminal_Value":
            valuation["PV_Terminal_Value"],

        "Terminal_Value_Share":
            valuation["PV_Terminal_Value"]
            / intrinsic_value,

        "Income_Filing_Date":
            intelligence["Income_Filing_Date"],

        "Equity_Filing_Date":
            intelligence["Equity_Filing_Date"],

        "Shares_Filing_Date":
            market["Shares_Filing_Date"],

        "Price_Date": market["Price_Date"],

        "Beta_Window_End":
            discount["Beta_Window_End"],

        "Risk_Free_Rate_Date":
            discount["Risk_Free_Rate_Date"],

        **valuation_range,
        **retention,
        **reliability,
    }


# ============================================================
# 6. INTEGRATION VALIDATION
# ============================================================

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    tickers = [
        "AAPL", "MSFT", "AMZN",
        "JPM", "WMT", "PG",
        "KO", "CVX", "NVDA",
    ]

    dates = [
        "2020-01-01",
        "2023-01-01",
        "2025-01-01",
    ]

    benchmark = fetch_market_history(
        "SPY",
        start="2015-01-01",
        end="2026-01-01"
    )

    rates = fetch_risk_free_rates()

    results = []
    unavailable = []

    for ticker in tickers:

        print(f"Processing {ticker}...")

        stock = fetch_market_history(
            ticker,
            start="2015-01-01",
            end="2026-01-01"
        )

        for date in dates:

            result = generate_adaptive_valuation(
                ticker,
                date,
                stock,
                benchmark,
                rates
            )

            if result is None:

                unavailable.append({
                    "Ticker": ticker,
                    "Observation_Date": date,
                })

                continue

            results.append(result)

    if not results:
        raise RuntimeError(
            "No integrated valuations generated."
        )

    df = pd.DataFrame(results)

    columns = [
        "Ticker",
        "Observation_Date",
        "Market_Cap",
        "Intrinsic_Value",
        "Valuation_Gap_Pct",
        "Cost_of_Equity",
        "Selected_Model_1Y",
        "Selection_Source_1Y",
        "Selection_Source_5Y",
        "Historical_Forecast_SMAPE",
    ]

    print("\nINTEGRATED ADAPTIVE VALUATIONS\n")

    print(
        df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nVALUATION GAP SUMMARY")

    print(
        df.groupby("Ticker")["Valuation_Gap_Pct"]
        .agg(["mean", "min", "max"])
        .round(4)
        .to_string()
    )

    print("\nFORECAST SELECTION SOURCES")

    print(df["Selection_Source_1Y"].value_counts())

    print("\nUNAVAILABLE VALUATIONS")

    if unavailable:
        print(
            pd.DataFrame(unavailable)
            .to_string(index=False)
        )
    else:
        print("None")

    for column in [
        "Income_Filing_Date",
        "Equity_Filing_Date",
        "Shares_Filing_Date",
        "Price_Date",
        "Beta_Window_End",
        "Risk_Free_Rate_Date",
    ]:

        assert (
            df[column] < df["Observation_Date"]
        ).all(), f"Date violation: {column}"

    assert (
        df["Cost_of_Equity"]
        > df["Terminal_Growth"]
    ).all()

    assert df[
        "Terminal_Retention_Ratio"
    ].between(0, 1).all()

    assert (
        df["Intrinsic_Value"] > 0
    ).all()

    assert np.isfinite(
        df["Intrinsic_Value"]
    ).all()

    df.to_csv(
        OUTPUT_DIR / "v2_integrated_valuations.csv",
        index=False
    )

    pd.DataFrame(
        unavailable,
        columns=["Ticker", "Observation_Date"]
    ).to_csv(
        OUTPUT_DIR / "v2_unavailable_valuations.csv",
        index=False
    )

    print("\nTotal successful valuations:", len(df))

    print("Unavailable valuations:", len(unavailable))

    print("\nIntegrated valuation validation passed.")