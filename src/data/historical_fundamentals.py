"""
IntrinsicIQ — Historical Fundamental Data Engine
ISE 537 Final Project

Retrieves SEC financial statements with historical filing dates
for point-in-time financial analysis.
"""

import os
import time
from functools import lru_cache

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

SEC_USER_AGENT = os.getenv("SEC_USER_AGENT")

BASE_URL = "https://data.sec.gov/api/xbrl/companyfacts"

COMPANIES = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "GOOGL": "0001652044",
    "AMZN": "0001018724",
    "JPM": "0000019617",
    "WMT": "0000104169",
    "PG": "0000080424",
    "KO": "0000021344",
    "JNJ": "0000200406",
    "XOM": "0000034088",
    "CVX": "0000093410",
    "HD": "0000354950",
}


@lru_cache(maxsize=32)
def fetch_company_facts(ticker):
    ticker = ticker.upper()

    if ticker not in COMPANIES:
        raise ValueError(f"Unsupported ticker: {ticker}")

    if not SEC_USER_AGENT:
        raise ValueError("SEC_USER_AGENT is missing from .env")

    cik = COMPANIES[ticker]

    headers = {
        "User-Agent": SEC_USER_AGENT,
        "Accept-Encoding": "gzip, deflate"
    }

    url = f"{BASE_URL}/CIK{cik}.json"

    response = requests.get(
        url,
        headers=headers,
        timeout=30
    )

    response.raise_for_status()

    time.sleep(0.2)

    return response.json()


def extract_financial_metric(
    company_facts,
    metric,
    unit="USD",
    taxonomy="us-gaap"
):
    facts = company_facts.get("facts", {}).get(taxonomy, {})

    if metric not in facts:
        return pd.DataFrame()

    observations = facts[metric]["units"].get(unit, [])

    df = pd.DataFrame(observations)

    if df.empty:
        return df

    df = df[df["form"].isin(["10-K", "10-Q"])].copy()

    for column in ["start", "end", "filed"]:
        if column in df.columns:
            df[column] = pd.to_datetime(
                df[column],
                errors="coerce"
            )

    df = df.dropna(subset=["end", "filed", "val"])

    df = df.sort_values(["end", "filed"])

    return df.reset_index(drop=True)


def available_as_of(df, observation_date):
    """
    Retain only financial observations filed before
    the historical observation date.
    """

    if df.empty:
        return df.copy()

    observation_date = pd.Timestamp(observation_date)

    available = df[
        (df["filed"] < observation_date)
        & (df["end"] <= observation_date)
    ].copy()

    return available.sort_values(["end", "filed"])


if __name__ == "__main__":

    facts = fetch_company_facts("AAPL")

    equity = extract_financial_metric(
        facts,
        "StockholdersEquity"
    )

    income = extract_financial_metric(
        facts,
        "NetIncomeLoss"
    )

    print("Company:", facts["entityName"])

    print("\nHistorical Equity Records:", len(equity))
    print(equity.tail())

    print("\nHistorical Net Income Records:", len(income))
    print(income.tail())

    historical_equity = available_as_of(
        equity,
        "2020-01-01"
    )

    print("\nEquity Information Available Before 2020:")
    print(historical_equity.tail())