"""
IntrinsicIQ - Historical Fundamental Data Engine
ISE 537 Final Project / V2

Dynamic SEC ticker resolution, persistent financial
data caching and point-in-time financial analysis.
"""

import os
import json
import time

from pathlib import Path
from datetime import datetime, timezone
from functools import lru_cache

import pandas as pd
import requests

from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


load_dotenv()

SEC_USER_AGENT = os.getenv("SEC_USER_AGENT")

BASE_URL = "https://data.sec.gov/api/xbrl/companyfacts"

TICKER_DIRECTORY_URL = (
    "https://www.sec.gov/files/company_tickers.json"
)

ROOT = Path(__file__).resolve().parents[2]

CACHE_DIR = ROOT / "data_cache" / "sec"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

DIRECTORY_CACHE = (
    CACHE_DIR / "company_tickers.json"
)

CACHE_MAX_AGE_HOURS = 168


# ============================================================
# 1. SEC CONNECTION
# ============================================================

@lru_cache(maxsize=1)
def get_sec_session():

    if not SEC_USER_AGENT:
        raise ValueError(
            "SEC_USER_AGENT is missing from .env"
        )

    session = requests.Session()

    session.headers.update({
        "User-Agent": SEC_USER_AGENT,
        "Accept-Encoding": "gzip, deflate",
    })

    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=2,
        status_forcelist=[
            429, 500, 502, 503, 504
        ],
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )

    adapter = HTTPAdapter(max_retries=retry)

    session.mount("https://", adapter)

    return session


def sec_get_json(url):

    session = get_sec_session()

    time.sleep(0.25)

    response = session.get(
        url,
        timeout=60
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# 2. CACHE MANAGEMENT
# ============================================================

def cache_is_fresh(path, max_age_hours=168):

    if not path.exists():
        return False

    age_hours = (
        time.time() - path.stat().st_mtime
    ) / 3600

    return age_hours <= max_age_hours


def write_json_cache(path, payload):

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(payload, file)

    temporary_path.replace(path)


def read_json_cache(path):

    with path.open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# 3. DYNAMIC TICKER-TO-CIK RESOLUTION
# ============================================================

def normalize_ticker(ticker):

    ticker = ticker.strip().upper()

    ticker = ticker.replace(".", "-")

    if not ticker.replace("-", "").isalnum():
        raise ValueError("Invalid ticker format.")

    return ticker


@lru_cache(maxsize=1)
def load_company_directory():

    directory = None

    if cache_is_fresh(DIRECTORY_CACHE):

        try:

            directory = read_json_cache(
                DIRECTORY_CACHE
            )

        except (OSError, ValueError):

            directory = None

    if directory is None:

        directory = sec_get_json(
            TICKER_DIRECTORY_URL
        )

        if not isinstance(directory, dict):
            raise ValueError(
                "Invalid SEC company directory."
            )

        write_json_cache(
            DIRECTORY_CACHE,
            directory
        )

    mapping = {}

    for company in directory.values():

        ticker = normalize_ticker(
            company["ticker"]
        )

        mapping[ticker] = {
            "CIK": str(
                company["cik_str"]
            ).zfill(10),

            "Company_Name": company["title"],
        }

    if not mapping:
        raise RuntimeError(
            "SEC company directory is empty."
        )

    return mapping


def resolve_company(ticker):

    ticker = normalize_ticker(ticker)

    directory = load_company_directory()

    if ticker not in directory:

        raise ValueError(
            f"Ticker not found in current SEC directory: "
            f"{ticker}"
        )

    return directory[ticker]


def resolve_cik(ticker):

    return resolve_company(ticker)["CIK"]


# ============================================================
# 4. HISTORICAL COMPANY FACTS
# ============================================================

@lru_cache(maxsize=128)
def fetch_company_facts(ticker):

    ticker = normalize_ticker(ticker)

    cache_path = CACHE_DIR / f"{ticker}.json"

    # Reuse existing financial_cache.py files.

    if cache_is_fresh(
        cache_path,
        CACHE_MAX_AGE_HOURS
    ):

        try:

            payload = read_json_cache(
                cache_path
            )

            facts = payload["Company_Facts"]

            if (
                isinstance(facts, dict)
                and facts.get("facts")
                and payload.get("Ticker") == ticker
            ):

                return facts

        except (OSError, ValueError, KeyError):

            pass

    cik = resolve_cik(ticker)

    url = f"{BASE_URL}/CIK{cik}.json"

    facts = sec_get_json(url)

    if not isinstance(facts, dict):
        raise ValueError(
            f"Invalid SEC response for {ticker}"
        )

    if not facts.get("facts"):
        raise ValueError(
            f"No SEC financial facts for {ticker}"
        )

    if str(facts.get("cik", "")).zfill(10) != cik:
        raise ValueError(
            f"SEC company identity mismatch: {ticker}"
        )

    payload = {
        "Ticker": ticker,

        "CIK": cik,

        "Downloaded_At": datetime.now(
            timezone.utc
        ).isoformat(),

        "Company_Facts": facts,
    }

    write_json_cache(
        cache_path,
        payload
    )

    return facts


# ============================================================
# 5. FINANCIAL METRIC EXTRACTION
# ============================================================

def extract_financial_metric(
    company_facts,
    metric,
    unit="USD",
    taxonomy="us-gaap"
):

    facts = company_facts.get(
        "facts", {}
    ).get(taxonomy, {})

    if metric not in facts:
        return pd.DataFrame()

    observations = facts[metric]["units"].get(
        unit, []
    )

    df = pd.DataFrame(observations)

    if df.empty:
        return df

    df = df[
        df["form"].isin(["10-K", "10-Q"])
    ].copy()

    for column in ["start", "end", "filed"]:

        if column in df.columns:

            df[column] = pd.to_datetime(
                df[column],
                errors="coerce"
            )

    df = df.dropna(
        subset=["end", "filed", "val"]
    )

    df = df.sort_values(
        ["end", "filed"]
    )

    return df.reset_index(drop=True)


# ============================================================
# 6. POINT-IN-TIME FILTERING
# ============================================================

def available_as_of(df, observation_date):

    if df.empty:
        return df.copy()

    observation_date = pd.Timestamp(
        observation_date
    )

    available = df[
        (df["filed"] < observation_date)
        & (df["end"] <= observation_date)
    ].copy()

    return available.sort_values(
        ["end", "filed"]
    )


# ============================================================
# 7. MODULE VALIDATION
# ============================================================

if __name__ == "__main__":

    directory = load_company_directory()

    print("\nSEC COMPANY DIRECTORY")

    print(
        "Available ticker mappings:",
        len(directory)
    )

    test_tickers = [
        "AAPL",
        "NVDA",
        "BAC",
        "UNH",
        "COST",
        "CAT",
        "NEE",
        "META",
    ]

    results = []

    for ticker in test_tickers:

        try:

            company = resolve_company(ticker)

            facts = fetch_company_facts(ticker)

            tags = facts.get(
                "facts", {}
            ).get("us-gaap", {})

            results.append({
                "Ticker": ticker,
                "CIK": company["CIK"],
                "Company": facts.get("entityName"),
                "Accounting_Tags": len(tags),
                "Status": "Success",
            })

        except Exception as error:

            results.append({
                "Ticker": ticker,
                "Status": str(error),
            })

    df = pd.DataFrame(results)

    print("\nDYNAMIC COMPANY RESOLUTION TEST\n")

    print(df.to_string(index=False))

    print("\nSuccessful companies:")

    print(
        (df["Status"] == "Success").sum()
    )

    print("\nCache location:", CACHE_DIR)