"""
IntrinsicIQ V2 - Diversified Research Universe

Defines a multi-sector company universe for financial
forecasting, model selection and generalization testing.
"""

import pandas as pd


COMPANY_UNIVERSE = {
    "Technology": [
        "AAPL", "MSFT", "NVDA", "AVGO", "ORCL",
        "CRM", "AMD", "INTC", "ADBE", "CSCO",
    ],

    "Financials": [
        "JPM", "BAC", "WFC", "GS", "MS",
        "C", "USB", "PNC", "AXP", "BLK",
    ],

    "Healthcare": [
        "JNJ", "UNH", "PFE", "MRK", "ABBV",
        "LLY", "AMGN", "GILD", "BMY", "MDT",
    ],

    "Consumer_Staples": [
        "WMT", "PG", "KO", "PEP", "COST",
        "CL", "KMB", "GIS", "KDP", "HSY",
    ],

    "Consumer_Discretionary": [
        "AMZN", "HD", "LOW", "MCD", "SBUX",
        "NKE", "TGT", "TJX", "MAR", "GM",
    ],

    "Energy": [
        "XOM", "CVX", "COP", "EOG", "SLB",
        "OXY", "PSX", "VLO", "MPC", "HAL",
    ],

    "Industrials": [
        "CAT", "DE", "HON", "GE", "UPS",
        "FDX", "UNP", "CSX", "LMT", "EMR",
    ],

    "Utilities": [
        "NEE", "DUK", "SO", "AEP", "EXC",
    ],

    "Materials": [
        "LIN", "APD", "SHW", "FCX", "NUE",
    ],

    "Communication_Services": [
        "META", "NFLX", "DIS", "VZ", "T",
    ],
}


def get_company_universe():

    rows = []

    for sector, tickers in COMPANY_UNIVERSE.items():

        for ticker in tickers:

            rows.append({
                "Ticker": ticker,
                "Sector": sector,
            })

    universe = pd.DataFrame(rows)

    assert not universe["Ticker"].duplicated().any()

    return universe


def get_all_tickers():

    return get_company_universe()["Ticker"].tolist()


def get_company_sector(ticker):

    for sector, tickers in COMPANY_UNIVERSE.items():

        if ticker.upper() in tickers:
            return sector

    return "Unknown"


if __name__ == "__main__":

    universe = get_company_universe()

    print("\nINTRINSICIQ V2 COMPANY UNIVERSE\n")

    print(universe.groupby("Sector").size())

    print("\nTotal companies:", len(universe))
    print("Total sectors:", universe["Sector"].nunique())

    print("\nDuplicate tickers:",
          universe["Ticker"].duplicated().sum())

    print("\nCompany universe validation passed.")