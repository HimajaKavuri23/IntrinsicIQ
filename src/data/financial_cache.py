"""
IntrinsicIQ V2 - Persistent Financial Data Cache

Stores SEC company facts locally to reduce repeated
network requests during historical financial analysis.
"""

import json
import time

from pathlib import Path
from datetime import datetime, timezone
from functools import lru_cache

import pandas as pd

from src.data.historical_fundamentals import (
    fetch_company_facts,
)

from src.data.company_universe import (
    get_company_universe,
)


ROOT = Path(__file__).resolve().parents[2]

CACHE_DIR = ROOT / "data_cache" / "sec"

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CACHE_MAX_AGE_HOURS = 24 * 7


def get_cache_path(ticker):

    ticker = ticker.upper()

    if not ticker.replace("-", "").replace(".", "").isalnum():
        raise ValueError("Invalid ticker.")

    return CACHE_DIR / f"{ticker}.json"


def cache_is_valid(path, max_age_hours):

    if not path.exists():
        return False

    age_hours = (
        time.time() - path.stat().st_mtime
    ) / 3600

    return age_hours <= max_age_hours


def read_cached_facts(path):

    with path.open("r", encoding="utf-8") as file:

        payload = json.load(file)

    facts = payload["Company_Facts"]

    if not isinstance(facts, dict) or not facts.get("facts"):
        raise ValueError("Invalid cached financial data.")

    return facts


@lru_cache(maxsize=128)
def get_cached_company_facts(
    ticker,
    max_age_hours=CACHE_MAX_AGE_HOURS
):

    ticker = ticker.upper()

    path = get_cache_path(ticker)

    if cache_is_valid(path, max_age_hours):

        try:

            return read_cached_facts(path)

        except (OSError, ValueError, KeyError):

            pass

    facts = fetch_company_facts(ticker)

    if not isinstance(facts, dict) or not facts.get("facts"):

        raise ValueError(
            f"No valid SEC company facts for {ticker}"
        )

    payload = {
        "Ticker": ticker,

        "Downloaded_At": datetime.now(
            timezone.utc
        ).isoformat(),

        "Company_Facts": facts,
    }

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(payload, file)

    temporary_path.replace(path)

    return facts


def build_financial_cache():

    universe = get_company_universe()

    results = []

    for index, row in universe.iterrows():

        ticker = row["Ticker"]
        sector = row["Sector"]

        print(
            f"[{index + 1}/{len(universe)}] "
            f"Processing {ticker}..."
        )

        path = get_cache_path(ticker)

        previously_cached = cache_is_valid(
            path,
            CACHE_MAX_AGE_HOURS
        )

        try:

            facts = get_cached_company_facts(
                ticker
            )

            tags = facts.get(
                "facts", {}
            ).get("us-gaap", {})

            results.append({
                "Ticker": ticker,
                "Sector": sector,

                "Company_Name": facts.get(
                    "entityName", ticker
                ),

                "Accounting_Tags": len(tags),

                "Cache_Size_MB":
                    path.stat().st_size / 1e6,

                "Previously_Cached":
                    previously_cached,

                "Status": "Success",

                "Error": "",
            })

            print(
                f"  Success | "
                f"{len(tags)} accounting tags"
            )

        except Exception as error:

            results.append({
                "Ticker": ticker,
                "Sector": sector,
                "Company_Name": "",
                "Accounting_Tags": 0,
                "Cache_Size_MB": 0,
                "Previously_Cached": False,
                "Status": "Failed",
                "Error": str(error),
            })

            print(f"  Failed: {error}")

        # Conservative request pacing.
        time.sleep(0.5)

    return pd.DataFrame(results)


if __name__ == "__main__":

    results = build_financial_cache()

    successful = results[
        results["Status"] == "Success"
    ]

    failed = results[
        results["Status"] == "Failed"
    ]

    print("\nFINANCIAL CACHE SUMMARY")

    print("Requested companies:", len(results))
    print("Successful companies:", len(successful))
    print("Failed companies:", len(failed))

    print(
        "Total accounting tags:",
        successful["Accounting_Tags"].sum()
    )

    print(
        "Total cache size (MB):",
        round(successful["Cache_Size_MB"].sum(), 2)
    )

    print("\nSUCCESSFUL COVERAGE BY SECTOR")

    print(
        successful.groupby("Sector").size()
    )

    if not failed.empty:

        print("\nFAILED COMPANIES")

        print(
            failed[["Ticker", "Error"]]
            .to_string(index=False)
        )

    output_dir = ROOT / "results"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        output_dir / "v2_company_coverage.csv",
        index=False
    )

    print("\nCache location:", CACHE_DIR)

    print("\nFinancial cache construction completed.")