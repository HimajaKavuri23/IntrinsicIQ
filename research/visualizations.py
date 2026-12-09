"""
IntrinsicIQ - Final Research Visualizations
ISE 537 Final Project

Generates publication-quality figures from existing
experimental results without retraining any models.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "research" / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (12, 7),
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "legend.frameon": False,
})

NAVY = "#142D4E"
TEAL = "#008C95"
BLUE = "#527BA5"
GRAY = "#9CA3AF"
GOLD = "#D4A017"
RED = "#B85C5C"

LABELS = {
    "M0_Historical_Mean": "Historical Mean",
    "M1_Market_OLS": "Market OLS",
    "M2_Fundamental_OLS": "Fundamental OLS",
    "M4_Fundamental_LASSO": "Fundamental LASSO",
    "M5_IntrinsicIQ_V1_LASSO": "IntrinsicIQ V1",
    "M6_IntrinsicIQ_V2_LASSO": "IntrinsicIQ V2",
    "SPY_Buy_and_Hold": "SPY",
    "Equal_Weight": "Equal Weight",
}

COLORS = {
    "IntrinsicIQ V2": TEAL,
    "IntrinsicIQ V1": NAVY,
    "Historical Mean": GRAY,
    "SPY": GRAY,
    "Equal Weight": GOLD,
    "Market OLS": BLUE,
    "Fundamental OLS": RED,
    "Fundamental LASSO": "#7666A5",
}


def load(filename, **kwargs):
    return pd.read_csv(RESULTS / filename, **kwargs)


def save(fig, name):

    fig.tight_layout()

    for extension in ["png", "pdf"]:

        fig.savefig(
            FIGURES / f"{name}.{extension}",
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)

    print(f"Generated: {name}")


# ============================================================
# 1. FINANCIAL DATABASE COVERAGE
# ============================================================

panel = load("v2_financial_panel.csv")

coverage = (
    panel.groupby("Sector")
    .size()
    .sort_values()
)

fig, ax = plt.subplots()

bars = ax.barh(
    coverage.index.str.replace("_", " "),
    coverage.values,
    color=TEAL
)

ax.bar_label(bars, padding=5)

ax.set_title("Historical Financial Database Coverage")
ax.set_xlabel("Quarterly financial observations")

ax.set_xlim(0, coverage.max() * 1.15)

save(fig, "01_financial_database_coverage")


# ============================================================
# 2. EARNINGS FORECAST PERFORMANCE
# ============================================================

forecast = load("v2_forecast_performance.csv")

methods = [
    "Persistence",
    "Adaptive_Growth",
    "Historical_Normalization",
    "Equal_Weight_Ensemble",
    "Intelligent_Ensemble",
]

data = forecast[
    forecast["Method"].isin(methods)
].pivot(
    index="Horizon_Years",
    columns="Method",
    values="Mean_Normalized_Error"
)

data = data.reindex(columns=methods)

fig, ax = plt.subplots()

data.plot(
    kind="bar",
    ax=ax,
    color=[GRAY, BLUE, GOLD, NAVY, TEAL],
    width=0.8
)

ax.set_title("Earnings Forecast Error by Horizon")
ax.set_xlabel("Forecast horizon (years)")
ax.set_ylabel("Mean normalized absolute error")
ax.tick_params(axis="x", rotation=0)

ax.legend(
    [m.replace("_", " ") for m in methods],
    loc="upper left"
)

save(fig, "02_earnings_forecast_performance")


# ============================================================
# 3. HELD-OUT COMPANY GENERALIZATION
# ============================================================

unseen = load("v2_unseen_company_performance.csv")

data = unseen[
    unseen["Method"].isin([
        "Persistence",
        "Intelligent_Ensemble"
    ])
].pivot(
    index="Horizon_Years",
    columns="Method",
    values="Mean_Normalized_Error"
)

data = data[["Persistence", "Intelligent_Ensemble"]]

fig, ax = plt.subplots()

data.plot(
    kind="bar",
    ax=ax,
    color=[GRAY, TEAL],
    width=0.65
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=3)

ax.set_title("Forecast Generalization to Held-Out Companies")
ax.set_xlabel("Forecast horizon (years)")
ax.set_ylabel("Mean normalized absolute error")
ax.tick_params(axis="x", rotation=0)

ax.legend(["Persistence", "Intelligent Ensemble"])

save(fig, "03_held_out_company_generalization")


# ============================================================
# 4. FORECAST UNCERTAINTY COVERAGE
# ============================================================

uncertainty = load("v2_forecast_uncertainty.csv")

coverage = (
    uncertainty.groupby("Horizon_Years")["Covered"]
    .mean()
    * 100
)

fig, ax = plt.subplots()

bars = ax.bar(
    coverage.index,
    coverage.values,
    color=TEAL,
    width=0.55
)

ax.bar_label(bars, fmt="%.1f%%", padding=4)

ax.axhline(
    90,
    color=RED,
    linestyle="--",
    label="Nominal 90% coverage"
)

ax.set_title("Empirical Earnings Forecast Interval Coverage")
ax.set_xlabel("Forecast horizon (years)")
ax.set_ylabel("Observed coverage (%)")
ax.set_ylim(0, 105)
ax.set_xticks(coverage.index)
ax.legend()

save(fig, "04_forecast_uncertainty")


# ============================================================
# 5. MATCHED RETURN PREDICTION PERFORMANCE
# ============================================================

predictive = load("v2_predictive_performance.csv")

predictive["Label"] = predictive["Model"].map(LABELS)

data = predictive.sort_values("RMSE", ascending=False)

fig, ax = plt.subplots()

bars = ax.barh(
    data["Label"],
    data["RMSE"],
    color=[
        COLORS.get(label, BLUE)
        for label in data["Label"]
    ]
)

ax.bar_label(bars, fmt="%.5f", padding=4)

ax.set_title("Matched Out-of-Sample Return Prediction Error")
ax.set_xlabel("Root mean squared error")
ax.set_xlim(0, data["RMSE"].max() * 1.15)

save(fig, "05_return_prediction_rmse")


# ============================================================
# 6. MULTI-HORIZON CLASSIFICATION PERFORMANCE
# ============================================================

enhanced = load("enhanced_performance.csv")

fig, ax = plt.subplots()

for model, color in [
    ("Market", BLUE),
    ("Fundamental", GRAY),
    ("IntrinsicIQ_V1", NAVY),
    ("IntrinsicIQ_V2", TEAL),
]:

    data = enhanced[
        enhanced["Model"] == model
    ].sort_values("Horizon_Months")

    ax.plot(
        data["Horizon_Months"],
        data["ROC_AUC"],
        marker="o",
        linewidth=2.5,
        color=color,
        label=model.replace("_", " ")
    )

ax.axhline(
    0.5,
    color=RED,
    linestyle="--",
    label="Random discrimination"
)

ax.set_title("Market Outperformance Classification")
ax.set_xlabel("Forecast horizon (months)")
ax.set_ylabel("ROC-AUC")
ax.set_xticks([1, 3, 6, 12])
ax.legend()

save(fig, "06_multi_horizon_classification")


# ============================================================
# 7. CROSS-SECTIONAL RANKING PERFORMANCE
# ============================================================

fig, ax = plt.subplots()

for model, color in [
    ("Market", BLUE),
    ("Fundamental", GRAY),
    ("IntrinsicIQ_V1", NAVY),
    ("IntrinsicIQ_V2", TEAL),
]:

    data = enhanced[
        enhanced["Model"] == model
    ].sort_values("Horizon_Months")

    ax.plot(
        data["Horizon_Months"],
        data["Mean_Probability_Rank_IC"],
        marker="o",
        linewidth=2.5,
        color=color,
        label=model.replace("_", " ")
    )

ax.axhline(0, color=GRAY, linestyle="--")

ax.set_title("Probability-Based Stock Ranking Performance")
ax.set_xlabel("Forecast horizon (months)")
ax.set_ylabel("Mean Spearman rank correlation")
ax.set_xticks([1, 3, 6, 12])
ax.legend()

save(fig, "07_stock_ranking_performance")


# ============================================================
# 8. CUMULATIVE PORTFOLIO WEALTH
# ============================================================

portfolios = load(
    "portfolio_monthly_returns.csv",
    parse_dates=["Observation_Date", "Entry_Date", "Exit_Date"]
)

portfolios["Label"] = portfolios["Strategy"].map(LABELS)

fig, ax = plt.subplots()

for label in [
    "SPY",
    "Equal Weight",
    "Market OLS",
    "IntrinsicIQ V1",
    "IntrinsicIQ V2",
]:

    data = portfolios[
        portfolios["Label"] == label
    ].sort_values("Exit_Date")

    dates = [data["Entry_Date"].iloc[0]]
    dates += data["Exit_Date"].tolist()

    values = [100000]
    values += data["Portfolio_Value"].tolist()

    ax.plot(
        dates,
        values,
        color=COLORS[label],
        linewidth=3 if label == "IntrinsicIQ V2" else 1.8,
        label=label
    )

ax.set_title("Portfolio Wealth After Transaction Costs")
ax.set_xlabel("Date")
ax.set_ylabel("Simulated portfolio value ($)")
ax.legend()

ax.yaxis.set_major_formatter(
    plt.FuncFormatter(lambda x, _: f"${x:,.0f}")
)

save(fig, "08_portfolio_wealth")


# ============================================================
# 9. PORTFOLIO DRAWDOWNS
# ============================================================

fig, ax = plt.subplots()

for label in [
    "SPY",
    "Equal Weight",
    "IntrinsicIQ V1",
    "IntrinsicIQ V2",
]:

    data = portfolios[
        portfolios["Label"] == label
    ].sort_values("Exit_Date")

    wealth = np.concatenate([
        [100000],
        data["Portfolio_Value"].to_numpy()
    ])

    drawdown = (
        wealth / np.maximum.accumulate(wealth) - 1
    )

    dates = [data["Entry_Date"].iloc[0]]
    dates += data["Exit_Date"].tolist()

    ax.plot(
        dates,
        drawdown,
        color=COLORS[label],
        linewidth=2,
        label=label
    )

ax.set_title("Portfolio Drawdown Comparison")
ax.set_xlabel("Date")
ax.set_ylabel("Drawdown from previous peak")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend()

save(fig, "09_portfolio_drawdowns")


# ============================================================
# 10. RISK-RETURN COMPARISON
# ============================================================

performance = load("portfolio_performance.csv")

performance["Label"] = performance["Strategy"].map(LABELS)

fig, ax = plt.subplots()

offsets = {
    "IntrinsicIQ V1": (10, 12),
    "Fundamental LASSO": (10, -18),
    "Market OLS": (-90, 12),
    "IntrinsicIQ V2": (10, -12),
    "Fundamental OLS": (10, 0),
    "Equal Weight": (10, 0),
    "SPY": (10, 0),
}

for _, row in performance.iterrows():

    label = row["Label"]

    x = row["Annualized_Volatility_Pct"]
    y = row["Annualized_Return_Pct"]

    ax.scatter(
        x,
        y,
        s=110,
        color=COLORS.get(label, BLUE),
        zorder=3
    )

    ax.annotate(
        label,
        (x, y),
        xytext=offsets.get(label, (8, 8)),
        textcoords="offset points",
        fontsize=10
    )

ax.set_title("Annualized Portfolio Risk and Return")
ax.set_xlabel("Annualized volatility (%)")
ax.set_ylabel("Annualized net return (%)")
ax.margins(0.25)

save(fig, "10_portfolio_risk_return")


# ============================================================
# 11. PORTFOLIO TURNOVER
# ============================================================

data = performance.sort_values(
    "Average_Monthly_Turnover_Pct"
)

fig, ax = plt.subplots()

bars = ax.barh(
    data["Label"],
    data["Average_Monthly_Turnover_Pct"],
    color=[
        COLORS.get(label, BLUE)
        for label in data["Label"]
    ]
)

ax.bar_label(bars, fmt="%.1f%%", padding=4)

ax.set_title("Average Monthly Portfolio Turnover")
ax.set_xlabel("Gross traded weight (%)")
ax.set_xlim(
    0,
    data["Average_Monthly_Turnover_Pct"].max() * 1.2
)

save(fig, "11_portfolio_turnover")


# ============================================================
# 12. ADAPTIVE VALUATION COMPARISON
# ============================================================

valuations = load(
    "v2_integrated_valuations.csv",
    parse_dates=["Observation_Date"]
)

data = valuations.pivot(
    index="Ticker",
    columns="Observation_Date",
    values="Valuation_Gap_Pct"
)

data.columns = [
    str(date.year)
    for date in data.columns
]

fig, ax = plt.subplots()

data.plot(
    kind="bar",
    ax=ax,
    color=[BLUE, NAVY, TEAL],
    width=0.8
)

ax.axhline(0, color=GRAY, linewidth=1)

ax.set_title("Historical Adaptive Valuation Gaps")
ax.set_xlabel("Company")
ax.set_ylabel("Estimated intrinsic value relative to market (%)")
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Observation year")

save(fig, "12_adaptive_valuation_gaps")


print("\n" + "=" * 60)
print("RESEARCH VISUALIZATIONS COMPLETED")
print("=" * 60)

print("PNG figures:", len(list(FIGURES.glob("*.png"))))
print("PDF figures:", len(list(FIGURES.glob("*.pdf"))))
print("Output directory:", FIGURES)