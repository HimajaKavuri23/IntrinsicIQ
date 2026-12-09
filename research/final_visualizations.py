"""
IntrinsicIQ | ISE 537
Final predictive intelligence research visualizations.
Uses completed experiments without retraining.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "research" / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (12, 7),
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.15,
    "legend.frameon": False,
})

LABELS = {
    "Market_OLS": "Market OLS",
    "Fundamental_OLS": "Fundamental OLS",
    "IntrinsicIQ_V1_OLS": "IntrinsicIQ V1",
    "Adaptive_Gap_Only_OLS": "Adaptive Valuation",
    "IntrinsicIQ_V2_OLS": "IntrinsicIQ V2",
    "Equal_Weight": "Equal Weight",
    "SPY": "S&P 500",
}

COLORS = {
    "Market_OLS": "#7893AD",
    "Fundamental_OLS": "#D4A017",
    "IntrinsicIQ_V1_OLS": "#008C95",
    "Adaptive_Gap_Only_OLS": "#142D4E",
    "IntrinsicIQ_V2_OLS": "#7666A5",
    "Equal_Weight": "#A0AEC0",
    "SPY": "#64748B",
}

MODELS = list(LABELS)[:5]


def load(name, **kwargs):
    return pd.read_csv(RESULTS / name, **kwargs)


def save(fig, name, note=None):

    if note:
        fig.text(
            0.02, 0.015, note,
            fontsize=9,
            color="#64748B",
            wrap=True
        )

    fig.tight_layout(
        rect=[0, 0.055 if note else 0, 1, 1]
    )

    for ext in ["png", "pdf"]:
        fig.savefig(
            FIGURES / f"{name}.{ext}",
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)
    print("Generated:", name)


# 1. Research universe

df = load("v2_research_dataset.csv")

coverage = df.groupby("Sector").size().sort_values()

fig, ax = plt.subplots()

bars = ax.barh(
    coverage.index.str.replace("_", " "),
    coverage.values,
    color="#008C95"
)

ax.bar_label(bars, padding=5)
ax.set_xlim(0, coverage.max() * 1.18)
ax.set_title("Research Universe: 83 Companies Across 10 Sectors")
ax.set_xlabel("Monthly research observations")

save(fig, "13_expanded_research_universe")


# 2. Out-of-sample predictive performance

performance = load("enhanced_performance.csv")

fig, ax = plt.subplots()

for model in MODELS:

    data = performance[
        performance["Model"] == model
    ].sort_values("Horizon_Months")

    ax.plot(
        data["Horizon_Months"],
        100 * data["Out_of_Sample_R2"],
        marker="o",
        linewidth=2.5,
        color=COLORS[model],
        label=LABELS[model]
    )

ax.axhline(0, color="#64748B", linestyle="--")
ax.set_xticks([1, 3, 6, 12])
ax.set_title("Predictive Performance Across Investment Horizons")
ax.set_xlabel("Prediction horizon (months)")
ax.set_ylabel("Out-of-sample R-squared (%)")
ax.legend()

save(
    fig,
    "14_multihorizon_predictive_performance",
    "Benchmark: expanding historical mean of excess returns."
)


# 3. Cross-sectional ranking

fig, ax = plt.subplots()

for model in MODELS:

    data = performance[
        performance["Model"] == model
    ].sort_values("Horizon_Months")

    ax.plot(
        data["Horizon_Months"],
        data["Mean_Return_Rank_IC"],
        marker="o",
        linewidth=2.5,
        color=COLORS[model],
        label=LABELS[model]
    )

ax.axhline(0, color="#64748B", linestyle="--")
ax.set_xticks([1, 3, 6, 12])
ax.set_title("Cross-Sectional Stock Ranking Performance")
ax.set_xlabel("Prediction horizon (months)")
ax.set_ylabel("Mean Spearman rank correlation")
ax.legend()

save(fig, "15_multihorizon_stock_ranking")


# 4. Economic signal performance

economic = load("economic_signal_summary.csv")

data = economic.pivot(
    index="Horizon_Months",
    columns="Model",
    values="Long_Short_Spread"
).reindex(columns=MODELS) * 100

fig, ax = plt.subplots()

data.plot(
    kind="bar",
    ax=ax,
    color=[COLORS[m] for m in MODELS],
    width=0.85
)

ax.set_title("Economic Value of Stock Selection Signals")
ax.set_xlabel("Holding horizon (months)")
ax.set_ylabel("Mean top-minus-bottom quintile return (%)")
ax.tick_params(axis="x", rotation=0)
ax.legend([LABELS[m] for m in MODELS])

save(
    fig,
    "16_economic_signal_performance",
    "Gross signal returns; overlapping observations; not compounded portfolio returns."
)


# 5. Statistical evidence

evidence = load("economic_statistical_evidence.csv")

data = evidence[
    (evidence["Horizon"] == 12)
    & (evidence["Benchmark"] == "Market_OLS")
].copy()

data["Label"] = (
    data["Model"].map(LABELS)
    + " | "
    + data["Metric"].map({
        "Rank_IC": "Rank IC",
        "Top_Quintile_Excess_Return": "Top quintile",
        "Long_Short_Spread": "Long-short spread"
    })
)

# Return differences only: consistent percentage-point units.
data = data[data["Metric"] != "Rank_IC"]

data = data.sort_values("Mean_Improvement")

fig, ax = plt.subplots()

for i, (_, row) in enumerate(data.iterrows()):

    mean = 100 * row["Mean_Improvement"]
    lower = 100 * row["CI_Lower"]
    upper = 100 * row["CI_Upper"]

    ax.hlines(
        i, lower, upper,
        color=COLORS[row["Model"]],
        linewidth=2.5
    )

    ax.scatter(
        mean, i,
        color=COLORS[row["Model"]],
        s=65,
        zorder=3
    )

ax.set_yticks(range(len(data)))
ax.set_yticklabels(data["Label"])
ax.axvline(0, color="#64748B", linestyle="--")

ax.set_title("Incremental Economic Value Relative to Market OLS")
ax.set_xlabel("Return improvement (percentage points)")

save(
    fig,
    "17_statistical_evidence",
    "Exploratory 95% block-bootstrap intervals; overlapping returns; no multiple-testing adjustment."
)


# 6. Twelve-month portfolio performance

portfolio = load("multihorizon_portfolio_performance.csv")

data = portfolio[
    portfolio["Horizon_Months"] == 12
].sort_values("Annualized_Return_Pct")

fig, ax = plt.subplots()

bars = ax.barh(
    data["Strategy"].map(LABELS),
    data["Annualized_Return_Pct"],
    color=[COLORS[m] for m in data["Strategy"]]
)

ax.bar_label(bars, fmt="%.2f%%", padding=5)

ax.set_xlim(
    0, data["Annualized_Return_Pct"].max() * 1.2
)

ax.set_title("Annualized Portfolio Returns After Transaction Costs")
ax.set_xlabel("Annualized return (%)")

save(
    fig,
    "18_annual_portfolio_performance",
    "Three non-overlapping annual holding periods; historical simulation; 0.1% transaction cost per traded dollar."
)


# 7. Portfolio wealth

wealth = load(
    "multihorizon_portfolios.csv",
    parse_dates=["Entry_Date", "Exit_Date"]
)

fig, ax = plt.subplots()

for model in LABELS:

    data = wealth[
        (wealth["Horizon_Months"] == 12)
        & (wealth["Strategy"] == model)
    ].sort_values("Exit_Date")

    dates = (
        [data["Entry_Date"].iloc[0]]
        + data["Exit_Date"].tolist()
    )

    values = [100000] + data["Portfolio_Value"].tolist()

    ax.plot(
        dates,
        values,
        marker="o",
        linewidth=3 if model == "IntrinsicIQ_V1_OLS" else 1.8,
        color=COLORS[model],
        label=LABELS[model]
    )

ax.set_title("Growth of $100,000: Annual Rebalancing")
ax.set_ylabel("Simulated portfolio value")
ax.yaxis.set_major_formatter(
    FuncFormatter(lambda x, _: f"${x:,.0f}")
)

ax.legend()

save(
    fig,
    "19_annual_portfolio_wealth",
    "Values observed at annual holding-period endpoints; intermediate portfolio paths are not measured."
)


# 8. Portfolio performance across all horizons

data = portfolio.pivot(
    index="Horizon_Months",
    columns="Strategy",
    values="Annualized_Return_Pct"
).reindex(columns=list(LABELS))

fig, ax = plt.subplots()

data.plot(
    kind="bar",
    ax=ax,
    color=[COLORS[m] for m in LABELS],
    width=0.88
)

ax.set_title("Portfolio Performance Across Rebalancing Horizons")
ax.set_xlabel("Holding period (months)")
ax.set_ylabel("Annualized net return (%)")
ax.tick_params(axis="x", rotation=0)
ax.legend([LABELS[m] for m in LABELS], ncol=2)

save(
    fig,
    "20_portfolio_horizon_comparison",
    "Holding periods: 47 monthly, 15 quarterly, 7 semiannual and 3 annual. Ending dates differ across horizons."
)


print("\nFINAL RESEARCH FIGURES GENERATED")
print("Output:", FIGURES)
