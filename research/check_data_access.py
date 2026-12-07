import yfinance as yf
import requests

# Test Yahoo Finance
stock = yf.Ticker("AAPL")

history = stock.history(
    start="2015-01-01",
    end="2026-01-01"
)

print("YAHOO FINANCE")
print("Historical records:", len(history))
print(history.head())

# Test SEC EDGAR
headers = {
    "User-Agent": "IntrinsicIQ Research your_email@example.com"
}

url = (
    "https://data.sec.gov/api/xbrl/companyfacts/"
    "CIK0000320193.json"
)

response = requests.get(url, headers=headers, timeout=30)

print("\nSEC EDGAR")
print("Status code:", response.status_code)

if response.status_code == 200:
    data = response.json()

    print("Company:", data["entityName"])
    print("Financial categories:", list(data["facts"].keys()))
else:
    print("SEC data retrieval failed.")