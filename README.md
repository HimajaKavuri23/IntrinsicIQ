<div align="center">

# IntrinsicIQ

### Fundamental Valuation. Predictive Intelligence. Quantitative Research.

**A hybrid financial intelligence platform for equity valuation, mispricing detection, earnings forecasting and portfolio analytics.**

[Launch IntrinsicIQ](https://valuation-engine.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

---

| Research Universe | Monthly Observations | Multi-Horizon Observations | Walk-Forward Predictions |
|:---:|:---:|:---:|:---:|
| **83 Companies** | **8,575** | **32,951** | **137,181** |

</div>

## Overview

IntrinsicIQ combines fundamental financial valuation, statistical learning, adaptive earnings forecasting, historical financial intelligence and generative AI within an interactive financial analytics platform.

The platform consists of two integrated workspaces:

- **Predictive Intelligence & Research:** Historical valuation, earnings forecasting, equity return prediction, statistical evaluation and portfolio simulation.
- **Live Equity Valuation:** Company-specific valuation, sensitivity analysis, Monte Carlo simulation, SEC filing retrieval and AI-assisted financial analysis.

The predictive intelligence module was developed as part of the ISE 537 final project at the University of Southern California.

## Research Objective

**IntrinsicIQ: A Hybrid Fundamental Valuation and Machine Learning Framework for Equity Mispricing Detection**

The research investigates whether incorporating residual income valuation signals into statistical and machine learning models improves future equity return prediction and stock selection relative to conventional market and fundamental predictors.

The framework evaluates Ordinary Least Squares (OLS), LASSO regularization and supplementary logistic classification using chronological historical validation.

## Selected Research Results

### Portfolio Performance

Historical simulation using twelve-month holding periods, top-quintile stock selection and transaction costs of 0.1% per traded dollar.

| Strategy | Annualized Return | Final Portfolio Value |
|---|---:|---:|
| **IntrinsicIQ V1 OLS** | **24.11%** | **$191,097** |
| Adaptive Valuation OLS | 22.65% | $184,421 |
| Fundamental OLS | 20.96% | $176,923 |
| Market OLS | 14.37% | $149,556 |
| IntrinsicIQ V2 OLS | 13.70% | $146,932 |
| Equal Weight | 10.24% | $133,934 |
| SPY | 8.51% | $127,751 |

IntrinsicIQ V1 achieved the highest annualized return among the evaluated twelve-month strategies, exceeding SPY by 15.60 percentage points.

![Annual Portfolio Performance](research/figures/18_annual_portfolio_performance.png)

![Portfolio Wealth](research/figures/19_annual_portfolio_wealth.png)

These results represent historical simulations with three non-overlapping annual holding periods, rather than evidence of persistent future investment superiority.

### Predictive Performance

Out-of-sample R-squared relative to the expanding historical mean benchmark:

| Model | 1 Month | 3 Months | 6 Months | 12 Months |
|---|---:|---:|---:|---:|
| Market OLS | 0.11% | 0.84% | 2.87% | 6.29% |
| Fundamental OLS | 0.04% | 0.93% | 3.56% | 8.06% |
| IntrinsicIQ V1 OLS | -0.11% | 0.21% | 1.77% | 6.95% |
| Adaptive Valuation OLS | 0.01% | 0.87% | 3.49% | 7.89% |
| IntrinsicIQ V2 OLS | -0.57% | -0.82% | -0.95% | -4.53% |

![Predictive Performance](research/figures/14_multihorizon_predictive_performance.png)

The results demonstrate stronger predictive performance at longer investment horizons. Conventional fundamental OLS achieves the lowest twelve-month prediction error, while valuation-enhanced models demonstrate selected economic stock-selection advantages.

### Economic Signal Evaluation

At the six-month horizon, IntrinsicIQ V1 achieved:

- Mean cross-sectional Rank IC of **0.1265**.
- Mean top-minus-bottom quintile return spread of **10.02%**.
- Positive long-short spreads in **80.95%** of evaluated observation months.

![Economic Signal Performance](research/figures/16_economic_signal_performance.png)

### Statistical Evidence

Selected twelve-month economic improvements relative to Market OLS:

| Comparison | Improvement | Nominal 95% Confidence Interval |
|---|---:|---:|
| V1 top-quintile excess return | +4.44 pp | +3.07 to +5.52 pp |
| Adaptive valuation top-quintile excess return | +3.71 pp | +2.48 to +4.93 pp |
| Adaptive valuation long-short spread | +3.71 pp | +2.06 to +5.12 pp |

![Statistical Evidence](research/figures/17_statistical_evidence.png)

Confidence intervals use block-bootstrap resampling. Findings are exploratory, involve overlapping return horizons and are not adjusted for multiple comparisons. Incremental statistical superiority over conventional fundamental predictors remains unestablished.

## System Architecture

```mermaid
flowchart TD
    A[SEC EDGAR Financial Statements] --> C[Point-in-Time Financial Database]
    B[Historical Market Data] --> C
    C --> D[Accounting Reconciliation]
    D --> E[Financial Feature Engineering]
    D --> F[Adaptive Earnings Forecasting]
    F --> G[Residual Income Valuation]
    E --> H[Predictive Intelligence]
    G --> H
    H --> I[OLS and LASSO]
    H --> J[Logistic Classification]
    I --> K[Chronological Walk-Forward Evaluation]
    J --> K
    K --> L[Statistical and Economic Evaluation]
    L --> M[Portfolio Backtesting]
    M --> N[Interactive Research Dashboard]
    O[Live Financial Data] --> P[Multi-Model Valuation]
    P --> Q[Monte Carlo and Sensitivity Analysis]
    Q --> R[AI Financial Analyst]
    R --> N
```

## Platform Capabilities

### 1. Historical Financial Intelligence

- SEC EDGAR financial statement ingestion.
- Point-in-time accounting information aligned by filing date.
- Historical market capitalization and stock-split reconciliation.
- Trailing twelve-month earnings calculations.
- Company-specific retention estimates.
- Historical beta and adaptive cost of equity estimation.
- Financial data provenance and validation.

![Research Coverage](research/figures/13_expanded_research_universe.png)

### 2. Fundamental Valuation

The platform supports multiple valuation methodologies:

- Discounted Cash Flow (DCF).
- Residual Income Model (RIM).
- FFO/AFFO valuation for real estate investment trusts.
- Relative valuation.
- Cash-flow-based alternative valuation.

The historical predictive research specifically uses residual income valuation to construct equity valuation-gap signals.

The Residual Income Model estimates intrinsic equity value as:

$$
V_0=B_0+\sum_{t=1}^{T}\frac{NI_t-r_eB_{t-1}}{(1+r_e)^t}+\frac{TV_T}{(1+r_e)^T}
$$

The valuation gap is defined as:

$$
G_t=\frac{V_t-M_t}{M_t}
$$

where V represents estimated intrinsic equity value and M represents observed market capitalization.

### 3. Adaptive Earnings Forecasting

The forecasting framework incorporates:

- Persistence benchmarks.
- Adaptive growth.
- Historical and cyclical normalization.
- Robust linear trends.
- Damped trends.
- Exponential smoothing.
- Regularized autoregression.
- Fundamental-driver forecasting.
- Adaptive model selection and ensemble forecasts.
- Empirical forecast uncertainty estimation.

Model selection uses historical forecasting evidence at global, sector and company levels.

### 4. Predictive Intelligence

The research compares conventional market indicators, fundamental accounting variables and valuation-enhanced features.

Market predictors include momentum and volatility. Fundamental predictors include return on equity, earnings yield and book-to-market.

Valuation-enhanced predictors incorporate conventional and adaptive valuation gaps, forecast earnings changes, forecast disagreement and historical forecast reliability.

Ordinary Least Squares:

$$
\hat{\beta}=\arg\min_{\beta}\|y-X\beta\|_2^2
$$

LASSO regularization:

$$
\hat{\beta}=\arg\min_{\beta}\left[\frac{1}{2n}\|y-X\beta\|_2^2+\lambda\|\beta\|_1\right]
$$

The evaluation covers one-, three-, six- and twelve-month investment horizons.

### 5. Validation and Overfitting Controls

- Chronological development and evaluation periods.
- Walk-forward model estimation.
- Training restricted to previously realized return targets.
- Training-only feature standardization.
- Training-only median imputation and winsorization in refined experiments.
- Chronological hyperparameter selection.
- LASSO coefficient shrinkage.
- Matched observations across competing models.
- Held-out company earnings forecast evaluation.
- Benchmark comparisons and exploratory block-bootstrap intervals.

Historical evaluation results informed subsequent research refinements. Revised experiments are therefore exploratory rather than independent confirmatory tests.

### 6. Portfolio Intelligence

- Historical portfolio simulations.
- Top-quintile stock selection.
- Non-overlapping holding periods.
- Transaction costs and portfolio weight drift.
- SPY and equal-weight benchmarks.
- Return, volatility, Sharpe ratio and turnover analysis.
- Holding-period endpoint drawdown measurement.
- Interactive portfolio playback.

![Portfolio Horizon Comparison](research/figures/20_portfolio_horizon_comparison.png)

### 7. AI Financial Analyst

The live valuation workspace includes two separate AI-assisted capabilities:

- **Executive Summary:** Structured interpretation of valuation results and company-specific financial risks.
- **Financial Question Answering:** User-directed questions grounded in calculated valuation outputs and retrieved SEC filing passages.

The AI layer uses semantic retrieval over SEC filings and the Anthropic API.

### 8. Interactive Financial Dashboard

- Animated market constellation with selectable company nodes.
- Historical company intelligence.
- Financial reporting provenance.
- Earnings forecast evaluation.
- Multi-horizon predictive model comparisons.
- Interactive portfolio simulations and playback.
- Statistical confidence interval visualization.
- Live valuation and AI-assisted financial analysis.

## Technology Stack

| Layer | Technologies |
|---|---|
| Financial Data | SEC EDGAR, yfinance |
| Data Engineering | Python, Pandas, NumPy |
| Statistical Learning | Scikit-learn, OLS, LASSO, Logistic Regression |
| Financial Modeling | Residual Income, DCF, CAPM, Monte Carlo |
| Statistical Evaluation | Chronological Validation, Block Bootstrap |
| AI and Retrieval | Anthropic SDK, Sentence Transformers, PyTorch |
| Visualization | Plotly, Matplotlib, HTML, CSS, JavaScript |
| Application | Streamlit, FastAPI |
| Version Control | Git, GitHub |

## Repository Structure

```text
IntrinsicIQ/
├── src/
│   ├── data/              # Historical and live financial data
│   ├── models/            # Fundamental valuation methodologies
│   ├── intelligence/      # Forecasting and predictive features
│   ├── evaluation/        # Model validation and portfolio testing
│   ├── dashboard/         # Interactive financial application
│   └── api/               # Programmatic application access
├── research/
│   ├── figures/           # Research visualizations
│   ├── visualizations.py
│   └── final_visualizations.py
├── results/               # Research datasets and empirical results
├── ai_analyst.py           # AI-assisted financial interpretation
├── rag_retriever.py        # Semantic financial document retrieval
├── sec_retriever.py        # SEC filing retrieval
├── requirements.txt
└── requirements-research.txt
```

## Installation

```bash
git clone https://github.com/HimajaKavuri23/IntrinsicIQ.git
cd IntrinsicIQ

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

streamlit run src/dashboard/app.py
```

For the AI Financial Analyst, configure an Anthropic API key in a local `.env` file:

```text
ANTHROPIC_API_KEY=your_api_key
```

API credentials must not be committed to version control.

## Research Reproducibility

The repository includes historical research datasets, parameter selection results, walk-forward predictions, statistical comparisons and portfolio simulation outputs.

Install the research dependencies before executing the evaluation scripts.

```bash
pip install -r requirements-research.txt
```

Regenerate the refined predictive evaluation:

```bash
python -m src.evaluation.refined_prediction
```

Regenerate the expanded multi-horizon evaluation:

```bash
python -m src.evaluation.enhanced_prediction
```

Regenerate portfolio simulations:

```bash
python -m src.evaluation.multihorizon_backtest
```

Regenerate final research figures:

```bash
python -m research.final_visualizations
```

Historical data retrieval and model evaluation may require additional execution time.

## Research Limitations

- Historical company selection may introduce survivorship bias.
- Fundamental valuation depends on accounting information and financial assumptions.
- Adaptive forecasting does not consistently outperform simpler benchmarks.
- LASSO can shrink valuation features to zero.
- Positive economic findings do not establish consistent incremental predictive superiority.
- Long-horizon portfolio simulations contain relatively few independent holding periods.
- Statistical comparisons are exploratory and unadjusted for multiple testing.
- Historical performance does not guarantee future returns.

## Future Development

IntrinsicIQ is designed to evolve toward an autonomous financial intelligence agent incorporating continuous financial monitoring, adaptive valuation, evidence-grounded reasoning and uncertainty-aware decision support.

## Author

**Himaja Kavuri**

MS Analytics | USC Viterbi School of Engineering

[Portfolio](https://himajakavuri23.github.io) · [LinkedIn](https://linkedin.com/in/himaja-kavuri) · [Live Application](https://valuation-engine.streamlit.app/)

---

*Developed for financial analytics research and educational purposes. IntrinsicIQ does not provide personalized investment advice.*

