
import json
from urllib.request import urlopen
from urllib.error import URLError, HTTPError

BASE_URL = "http://127.0.0.1:8000"

ENDPOINTS = [
    # Core
    "/",
    "/health",

    # Market Data
    "/api/v1/market/assets",
    "/api/v1/market/prices/AAPL",

    # Asset Intelligence
    "/api/v1/assets/",
    "/api/v1/assets/NVDA",

    # Market Regime
    "/api/v1/regimes/current",
    "/api/v1/regimes/history",
    "/api/v1/regimes/summary",
    "/api/v1/regimes/transitions",

    # Volatility
    "/api/v1/volatility/latest",
    "/api/v1/volatility/NVDA",
    "/api/v1/volatility/history/NVDA",

    # Portfolio
    "/api/v1/portfolios/performance",
    "/api/v1/portfolios/wealth",
    "/api/v1/portfolios/returns",
    "/api/v1/portfolios/weights/Equal_Weight",

    # Risk
    "/api/v1/risk/historical-var",
    "/api/v1/risk/parametric-var",
    "/api/v1/risk/stress-tests",
    "/api/v1/risk/contributions",
    "/api/v1/risk/concentration",
    "/api/v1/risk/var-backtest",
]


def run_tests():

    passed = 0
    failed = 0

    print("\nGLOBAL MARKET INTELLIGENCE API TEST")
    print("=" * 65)

    for endpoint in ENDPOINTS:

        try:
            with urlopen(
                BASE_URL + endpoint,
                timeout=15
            ) as response:

                status = response.status

                body = response.read().decode("utf-8")
                json.loads(body)

                if status == 200:
                    print(f"PASS | {endpoint}")
                    passed += 1
                else:
                    print(f"FAIL | {endpoint} | HTTP {status}")
                    failed += 1

        except (HTTPError, URLError, TimeoutError, ValueError) as error:
            print(f"FAIL | {endpoint} | {error}")
            failed += 1

    print("=" * 65)
    print(f"TOTAL TESTS: {len(ENDPOINTS)}")
    print(f"PASSED: {passed}")
    print(f"FAILED: {failed}")

    if failed == 0:
        print("\nALL API SMOKE TESTS PASSED")
    else:
        print("\nSOME API TESTS FAILED")


if __name__ == "__main__":
    run_tests()
