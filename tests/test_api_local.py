"""In-process API checks that do not require a running server or live database."""

from datetime import date

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from api.database.connection import Base, get_db
import api.database.connection as database_connection
from api.database.models import Asset, MarketPrice


@pytest.fixture()
def client():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        session = TestingSessionLocal()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestingSessionLocal() as session:
        session.add(Asset(ticker="AAPL", asset_name="Apple Inc.", asset_type="US Stock", exchange="NASDAQ"))
        session.add(MarketPrice(date=date(2026, 12, 11), ticker="AAPL", close_price=250.0))
        session.commit()

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_asset_list_and_lookup(client):
    response = client.get("/api/v1/assets/")
    assert response.status_code == 200
    assert response.json()["total_assets"] == 1
    assert response.json()["assets"][0]["ticker"] == "AAPL"

    assert client.get("/api/v1/assets/aapl").json()["ticker"] == "AAPL"
    assert client.get("/api/v1/assets/UNKNOWN").status_code == 404


def test_market_price_endpoint(client):
    response = client.get("/api/v1/market/prices/aapl")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ticker"] == "AAPL"
    assert payload["prices"][0]["close_price"] == 250.0


def test_market_price_limit_validation(client):
    assert client.get("/api/v1/market/prices/AAPL?limit=0").status_code == 422


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/v1/regimes/current",
        "/api/v1/regimes/history?limit=5",
        "/api/v1/regimes/summary",
        "/api/v1/regimes/transitions",
        "/api/v1/volatility/latest",
        "/api/v1/volatility/NVDA",
        "/api/v1/volatility/history/NVDA?limit=5",
        "/api/v1/portfolios/performance",
        "/api/v1/portfolios/wealth?limit=5",
        "/api/v1/portfolios/returns?limit=5",
        "/api/v1/portfolios/weights/Equal_Weight",
        "/api/v1/risk/historical-var",
        "/api/v1/risk/parametric-var",
        "/api/v1/risk/stress-tests",
        "/api/v1/risk/contributions",
        "/api/v1/risk/concentration",
        "/api/v1/risk/var-backtest",
    ],
)
def test_csv_backed_api_endpoints(client, endpoint):
    response = client.get(endpoint)
    assert response.status_code == 200, response.text
    assert response.json() is not None


def test_latest_portfolio_weights_are_normalized(client):
    response = client.get("/api/v1/portfolios/weights/Equal_Weight")
    assert response.status_code == 200
    payload = response.json()
    assert abs(payload["total_weight"] - 1.0) < 1e-6
    assert payload["allocations"]


def test_database_dependency_returns_service_unavailable_without_configuration(monkeypatch):
    monkeypatch.setattr(database_connection, "SessionLocal", None)
    dependency = database_connection.get_db()
    with pytest.raises(HTTPException) as error:
        next(dependency)
    assert error.value.status_code == 503
