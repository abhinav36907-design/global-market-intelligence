"""Live-server smoke tests; opt in after starting the FastAPI service."""

import json
import os
import urllib.request

import pytest

BASE_URL = os.getenv("GMI_API_BASE_URL", "http://127.0.0.1:8000")

ENDPOINTS = [
    "/", "/health",
    "/api/v1/market/assets", "/api/v1/market/prices/AAPL",
    "/api/v1/assets/", "/api/v1/assets/NVDA",
    "/api/v1/regimes/current", "/api/v1/regimes/history",
    "/api/v1/regimes/summary", "/api/v1/regimes/transitions",
    "/api/v1/volatility/latest", "/api/v1/volatility/NVDA",
    "/api/v1/volatility/history/NVDA",
    "/api/v1/portfolios/performance", "/api/v1/portfolios/wealth",
    "/api/v1/portfolios/returns", "/api/v1/portfolios/weights/Equal_Weight",
    "/api/v1/risk/historical-var", "/api/v1/risk/parametric-var",
    "/api/v1/risk/stress-tests", "/api/v1/risk/contributions",
    "/api/v1/risk/concentration", "/api/v1/risk/var-backtest",
]


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_API_TESTS") != "1",
    reason="Set RUN_LIVE_API_TESTS=1 after starting FastAPI to run live endpoint smoke tests.",
)
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_api_endpoint(endpoint):
    request = urllib.request.Request(BASE_URL + endpoint, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=15) as response:
        assert response.status == 200
        assert json.loads(response.read().decode("utf-8")) is not None
