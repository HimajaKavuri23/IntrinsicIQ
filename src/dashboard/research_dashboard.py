"""IntrinsicIQ — Predictive Intelligence Research Workspace."""

from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from src.dashboard.interactive_experience import (
    render_market_universe,
    render_portfolio_playback,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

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
    "IntrinsicIQ V1": "#2DD4BF",
    "Adaptive Valuation": "#6366F1",
    "IntrinsicIQ V2": "#A78BFA",
    "Fundamental OLS": "#FBBF24",
    "Market OLS": "#60A5FA",
    "Equal Weight": "#94A3B8",
    "S&P 500": "#64748B",
}


@st.cache_data
def load(name):
    return pd.read_csv(RESULTS / name)


def display_chart(fig, height=420):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="#0F1117",
        plot_bgcolor="#161820",
        font=dict(family="Inter", color="#E8EAF0"),
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", y=-0.2),
    )

    fig.update_xaxes(
        tickfont=dict(color="#CBD5E1"),
        title_font=dict(color="#CBD5E1"),
        gridcolor="rgba(148,163,184,.10)"
    )

    fig.update_yaxes(
        tickfont=dict(color="#CBD5E1"),
        title_font=dict(color="#CBD5E1"),
        gridcolor="rgba(148,163,184,.10)"
    )

    fig.update_layout(
        title_font=dict(color="#F1F5F9", size=18),
        legend_font=dict(color="#CBD5E1"),
        hoverlabel=dict(
            bgcolor="#101B30",
            font_color="#F1F5F9"
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None,
        config={
            "displaylogo": False,
            "scrollZoom": True
        }
    )


def render_research_dashboard():

    from src.dashboard.visual_engine import (
        apply_visual_theme,
        render_intelligence_hero,
    )

    apply_visual_theme()
    render_intelligence_hero()


    st.markdown("""
    <div style="padding:1rem 0 1.5rem">
        <div style="color:#2DD4BF;font-size:0.75rem;
                    letter-spacing:0.16em">
            INTRINSICIQ / RESEARCH INTELLIGENCE
        </div>
        <div style="font-family:DM Serif Display,serif;
                    font-size:2.6rem;color:#E8EAF0">
            Beyond Traditional Valuation
        </div>
        <div style="color:#9CA3AF;font-size:0.95rem">
            Fundamental valuation, statistical learning,
            equity mispricing detection and portfolio evaluation.
        </div>
    </div>
    """, unsafe_allow_html=True)

    try:
        dataset = load("v2_research_dataset.csv")
        performance = load("enhanced_performance.csv")
        predictions = load("enhanced_predictions.csv")
        portfolios = load("multihorizon_portfolios.csv")
        portfolio_summary = load(
            "multihorizon_portfolio_performance.csv"
        )
        economic = load("economic_signal_summary.csv")
        evidence = load("economic_statistical_evidence.csv")
        forecast = load("v2_forecast_performance.csv")
        uncertainty = load("v2_forecast_uncertainty.csv")
        valuations = load("v2_integrated_valuations.csv")
        parameters = load("enhanced_parameters.csv")

    except Exception as exc:
        st.error(f"Research data unavailable: {exc}")
        return

    a, b, c, d = st.columns(4)

    a.metric("Research universe", dataset["Ticker"].nunique())
    b.metric("Monthly observations", f"{len(dataset):,}")
    c.metric("Walk-forward predictions", f"{len(predictions):,}")
    d.metric("Prediction horizons", "1 / 3 / 6 / 12M")

    st.divider()

    tabs = st.tabs([
        "Research Overview",
        "Company Intelligence",
        "Earnings Forecasting",
        "Predictive Models",
        "Portfolio Lab",
        "Statistical Evidence",
        "Methodology"
    ])

    # RESEARCH OVERVIEW

    with tabs[0]:

        st.subheader("Research highlights")

        render_market_universe(dataset)


        annual = portfolio_summary[
            (portfolio_summary["Horizon_Months"] == 12)
            & (portfolio_summary["Strategy"] == "IntrinsicIQ_V1_OLS")
        ].iloc[0]

        spy = portfolio_summary[
            (portfolio_summary["Horizon_Months"] == 12)
            & (portfolio_summary["Strategy"] == "SPY")
        ].iloc[0]

        a, b, c = st.columns(3)

        a.metric(
            "V1 annualized portfolio return",
            f"{annual['Annualized_Return_Pct']:.2f}%",
            f"{annual['Annualized_Return_Pct'] - spy['Annualized_Return_Pct']:.2f} pp vs SPY"
        )

        b.metric(
            "Simulated terminal wealth",
            f"${annual['Final_Portfolio_Value']:,.0f}"
        )

        c.metric(
            "Annual holding periods",
            int(annual["Holding_Periods"])
        )

        st.caption(
            "Historical simulation with transaction costs. "
            "Three non-overlapping annual holding periods; "
            "not evidence of guaranteed future performance."
        )

        coverage = (
            dataset.groupby("Sector")
            .agg(
                Companies=("Ticker", "nunique"),
                Observations=("Ticker", "size")
            )
            .reset_index()
        )

        fig = px.bar(
            coverage.sort_values("Observations"),
            x="Observations",
            y="Sector",
            orientation="h",
            color_discrete_sequence=["#2DD4BF"],
            title="Historical research coverage"
        )

        display_chart(fig)

        st.markdown("""
        **Research objective**

        Investigate whether combining residual income valuation
        with OLS and LASSO improves future return prediction
        and equity mispricing detection.

        The expanded experiments identify stronger economic
        signals at longer horizons. Valuation-enhanced models
        show encouraging portfolio outcomes, although incremental
        predictive superiority over conventional fundamentals
        remains unproven.
        """)

    # COMPANY INTELLIGENCE

    with tabs[1]:

        st.subheader("Historical company intelligence")

        ticker = st.selectbox(
            "Research company",
            sorted(dataset["Ticker"].unique()),
            key="research_ticker"
        )

        company = dataset[
            dataset["Ticker"] == ticker
        ].sort_values("Observation_Date")

        dates = company["Observation_Date"].tolist()

        date = st.selectbox(
            "Historical observation date",
            dates[::-1],
            key="research_date"
        )

        row = company[
            company["Observation_Date"] == date
        ].iloc[0]

        a, b, c, d = st.columns(4)

        a.metric(
            "Market capitalization",
            f"${row['Market_Cap']/1e9:,.2f}B"
        )

        b.metric(
            "TTM net income",
            f"${row['TTM_Net_Income']/1e9:,.2f}B"
        )

        c.metric("ROE", f"{row['ROE']:.2%}")

        gap = row["Adaptive_Valuation_Gap"]

        d.metric(
            "Adaptive valuation gap",
            f"{gap:.2%}" if pd.notna(gap) else "Unavailable"
        )

        fig = go.Figure()

        for column, label in [
            ("Market_Cap", "Market capitalization"),
            ("Intrinsic_Value", "Conventional RIM"),
            ("V2_Intrinsic_Value", "Adaptive RIM"),
        ]:

            fig.add_trace(go.Scatter(
                x=company["Observation_Date"],
                y=company[column]/1e9,
                name=label,
                mode="lines",
                connectgaps=False
            ))

        fig.update_layout(
            title=f"{ticker} — historical valuation comparison",
            yaxis_title="Equity value ($ billions)"
        )

        display_chart(fig)

        st.markdown("#### Financial reporting provenance")

        columns = [
            "Income_Period_End",
            "Income_Filing_Date",
            "Equity_Period_End",
            "Equity_Filing_Date",
            "Shares_Filing_Date",
            "Price_Date",
            "Income_Method",
            "Equity_Method",
        ]

        st.dataframe(
            row[columns].rename("Value").astype(str).to_frame(),
            use_container_width=True
        )

        st.caption(
            "Historical point-in-time research data, not live "
            "investment recommendations."
        )

    # EARNINGS FORECASTING

    with tabs[2]:

        st.subheader("Adaptive earnings forecasting")

        methods = st.multiselect(
            "Forecasting methodologies",
            sorted(forecast["Method"].unique()),
            default=[
                "Persistence",
                "Equal_Weight_Ensemble",
                "Intelligent_Ensemble",
                "Fundamental_Driver"
            ],
            key="forecast_methods"
        )

        selected = forecast[
            forecast["Method"].isin(methods)
        ]

        fig = px.line(
            selected,
            x="Horizon_Years",
            y="Mean_SMAPE",
            color="Method",
            markers=True,
            title="Historical earnings forecast error"
        )

        display_chart(fig)

        coverage = (
            uncertainty.groupby("Horizon_Years")["Covered"]
            .mean()
            .reset_index(name="Coverage")
        )

        coverage["Coverage"] *= 100

        fig = px.bar(
            coverage,
            x="Horizon_Years",
            y="Coverage",
            color_discrete_sequence=["#2DD4BF"],
            title="Empirical forecast interval coverage"
        )

        fig.add_hline(
            y=90,
            line_dash="dash",
            annotation_text="Nominal 90% coverage"
        )

        display_chart(fig)

        st.caption(
            "Forecast intervals can be wide. Adaptive weighting "
            "has not consistently outperformed equal weighting."
        )

    # PREDICTIVE MODELS

    with tabs[3]:

        st.subheader("Walk-forward predictive evaluation")

        metric = st.selectbox(
            "Evaluation metric",
            [
                "Out_of_Sample_R2",
                "RMSE",
                "Mean_Return_Rank_IC"
            ]
        )

        data = performance[
            performance["Model"].isin(LABELS)
        ].copy()

        data["Strategy"] = data["Model"].map(LABELS)

        fig = px.line(
            data.sort_values("Horizon_Months"),
            x="Horizon_Months",
            y=metric,
            color="Strategy",
            color_discrete_map=COLORS,
            markers=True,
            title="Predictive performance by investment horizon"
        )

        if metric != "RMSE":
            fig.add_hline(y=0, line_dash="dash")

        display_chart(fig)

        horizon = st.select_slider(
            "Evaluation horizon",
            options=[1, 3, 6, 12],
            value=12,
            key="predictive_horizon"
        )

        table = performance[
            performance["Horizon_Months"] == horizon
        ][[
            "Model",
            "Observations",
            "RMSE",
            "Out_of_Sample_R2",
            "Mean_Return_Rank_IC"
        ]]

        st.dataframe(
            table.round(5),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "OLS and LASSO are evaluated on matched historical "
            "observations. Strong LASSO regularization frequently "
            "reduces predictions to the historical mean."
        )

    # PORTFOLIO LAB

    with tabs[4]:

        st.subheader("Historical portfolio simulation")

        horizon = st.select_slider(
            "Portfolio holding period (months)",
            options=[1, 3, 6, 12],
            value=12,
            key="portfolio_horizon"
        )

        render_portfolio_playback(
            portfolios, horizon, LABELS, COLORS
        )

        summary = portfolio_summary[
            portfolio_summary["Horizon_Months"] == horizon
        ].copy()

        summary["Label"] = summary["Strategy"].map(LABELS)

        fig = px.bar(
            summary.sort_values("Annualized_Return_Pct"),
            x="Annualized_Return_Pct",
            y="Label",
            color="Label",
            color_discrete_map=COLORS,
            orientation="h",
            title="Annualized net portfolio returns"
        )

        display_chart(fig)

        fig = go.Figure()

        for model, label in LABELS.items():

            data = portfolios[
                (portfolios["Horizon_Months"] == horizon)
                & (portfolios["Strategy"] == model)
            ].sort_values("Exit_Date")

            if data.empty:
                continue

            fig.add_trace(go.Scatter(
                x=[data["Entry_Date"].iloc[0]]
                  + data["Exit_Date"].tolist(),
                y=[100000]
                  + data["Portfolio_Value"].tolist(),
                mode="lines+markers",
                name=label,
                line=dict(color=COLORS[label])
            ))

        fig.update_layout(
            title="Growth of $100,000 after transaction costs",
            yaxis_title="Simulated portfolio value ($)"
        )

        display_chart(fig, 460)

        st.dataframe(
            summary[[
                "Label",
                "Holding_Periods",
                "Final_Portfolio_Value",
                "Annualized_Return_Pct",
                "Annualized_Volatility_Pct",
                "Sharpe_Zero_RF",
                "Maximum_Observed_Drawdown_Pct"
            ]].round(3),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Top-quintile selection, non-overlapping holding "
            "periods and 0.1% transaction cost per traded dollar. "
            "Drawdowns are measured at holding-period endpoints. "
            "Longer horizons have fewer independent observations."
        )

    # STATISTICAL EVIDENCE

    with tabs[5]:

        st.subheader("Incremental economic contribution")

        horizon = st.select_slider(
            "Statistical evaluation horizon",
            options=[1, 3, 6, 12],
            value=12,
            key="statistical_horizon"
        )

        benchmark = st.selectbox(
            "Comparison benchmark",
            ["Market_OLS", "Fundamental_OLS"]
        )

        metric = st.selectbox(
            "Economic metric",
            [
                "Top_Quintile_Excess_Return",
                "Long_Short_Spread",
                "Rank_IC"
            ]
        )

        data = evidence[
            (evidence["Horizon"] == horizon)
            & (evidence["Benchmark"] == benchmark)
            & (evidence["Metric"] == metric)
        ].copy()

        data["Label"] = data["Model"].map(LABELS)

        multiplier = 1 if metric == "Rank_IC" else 100

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=data["Mean_Improvement"] * multiplier,
            y=data["Label"],
            mode="markers",
            marker=dict(size=12, color="#2DD4BF"),
            error_x=dict(
                type="data",
                symmetric=False,
                array=(
                    data["CI_Upper"]
                    - data["Mean_Improvement"]
                ) * multiplier,
                arrayminus=(
                    data["Mean_Improvement"]
                    - data["CI_Lower"]
                ) * multiplier
            )
        ))

        fig.add_vline(x=0, line_dash="dash")

        fig.update_layout(
            title="Incremental performance with 95% intervals",
            xaxis_title=(
                "Rank correlation improvement"
                if metric == "Rank_IC"
                else "Return improvement (percentage points)"
            )
        )

        display_chart(fig)

        st.dataframe(
            data.round(5),
            use_container_width=True,
            hide_index=True
        )

        st.warning(
            "Exploratory block-bootstrap confidence intervals "
            "are unadjusted for multiple comparisons. "
            "The historical evaluation period has been examined "
            "during model development."
        )

    # METHODOLOGY

    with tabs[6]:

        st.subheader("Research methodology")

        st.markdown("""
        #### 1. Point-in-time financial data
        Historical accounting and market information is aligned
        using filing dates to prevent look-ahead bias.

        #### 2. Residual income valuation
        Intrinsic equity value equals current book equity plus
        the discounted value of future residual income.
        """)

        st.latex(
            r"V_0=B_0+\sum_{t=1}^{T}"
            r"\frac{NI_t-r_eB_{t-1}}{(1+r_e)^t}"
            r"+\frac{TV_T}{(1+r_e)^T}"
        )

        st.latex(r"Valuation\ Gap=\frac{V_0}{MarketCap}-1")

        st.markdown("#### 3. Ordinary least squares")

        st.latex(
            r"\hat{\beta}=\arg\min_\beta"
            r"\|y-X\beta\|_2^2"
        )

        st.markdown("#### 4. LASSO regularization")

        st.latex(
            r"\hat{\beta}=\arg\min_\beta"
            r"\left[\frac{1}{2n}\|y-X\beta\|_2^2"
            r"+\lambda\|\beta\|_1\right]"
        )

        st.markdown("""
        #### 5. Chronological validation
        Parameter selection uses development-period folds.
        Walk-forward training includes only realized targets.
        Imputation, winsorization and standardization are
        fitted on training observations.

        #### 6. Economic evaluation
        Predictions are evaluated against historical mean,
        market-only and conventional fundamental benchmarks.
        Portfolio simulations include transaction costs.

        #### 7. Research limitations
        - Historical sample selection and survivorship concerns.
        - Limited independent long-horizon holding periods.
        - Forecast uncertainty and conservative valuations.
        - Weak incremental predictive value of some features.
        - Exploratory statistical comparisons.
        """)

        st.markdown("#### Selected model parameters")

        st.dataframe(
            parameters.round(6),
            use_container_width=True,
            hide_index=True
        )
