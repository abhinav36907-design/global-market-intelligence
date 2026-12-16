"""In-process tests for database-backed FastAPI routes.

These tests use an isolated SQLite database and do not require a live Neon or
PostgreSQL instance. PostgreSQL connectivity is covered separately by
``test_db_connection.py`` when DATABASE_URL is configured.
"""

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.database.connection import Base, get_db
from api.database.models import Asset, MarketPrice
from api.main import app


@pytest.fixture()
def client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    assets = [
        ("AAPL", "Apple Inc.", "US Stock", "NASDAQ"),
        ("MSFT", "Microsoft Corporation", "US Stock", "NASDAQ"),
        ("NVDA", "NVIDIA Corporation", "US Stock", "NASDAQ"),
        ("AMZN", "Amazon.com Inc.", "US Stock", "NASDAQ"),
        ("GOOGL", "Alphabet Inc.", "US Stock", "NASDAQ"),
        ("ASML", "ASML Holding N.V.", "International Stock", "NASDAQ"),
        ("TSM", "Taiwan Semiconductor Manufacturing Company", "International Stock", "NYSE"),
        ("BABA", "Alibaba Group Holding Limited", "International Stock", "NYSE"),
        ("SPY", "SPDR S&P 500 ETF Trust", "Equity ETF", "NYSE Arca"),
        ("QQQ", "Invesco QQQ Trust", "Equity ETF", "NASDAQ"),
        ("EFA", "iShares MSCI EAFE ETF", "Equity ETF", "NYSE Arca"),
        ("EEM", "iShares MSCI Emerging Markets ETF", "Equity ETF", "NYSE Arca"),
        ("GLD", "SPDR Gold Shares", "Gold ETF", "NYSE Arca"),
        ("IAU", "iShares Gold Trust", "Gold ETF", "NYSE Arca"),
    ]

    with TestingSessionLocal() as db:
        db.add_all(
            [
                Asset(
                    ticker=ticker,
                    asset_name=name,
                    asset_type=asset_type,
                    exchange=exchange,
                )
                for ticker, name, asset_type, exchange in assets
            ]
        )

        start = date(2026, 12, 1)
        db.add_all(
            [
                MarketPrice(
                    date=start + timedelta(days=offset),
                    ticker=ticker,
                    close_price=100 + offset,
                )
                for ticker, *_ in assets
                for offset in range(3)
            ]
        )
        db.commit()

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.pop(get_db, None)
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_assets_endpoint_returns_all_14_assets(client):
    response = client.get("/api/v1/assets/")
    assert response.status_code == 200
    assert response.json()["total_assets"] == 14


def test_asset_detail_endpoint_returns_requested_asset(client):
    response = client.get("/api/v1/assets/nvda")
    assert response.status_code == 200
    assert response.json()["ticker"] == "NVDA"


def test_unknown_asset_returns_404(client):
    response = client.get("/api/v1/assets/UNKNOWN")
    assert response.status_code == 404


def test_market_assets_endpoint_returns_all_14_tickers(client):
    response = client.get("/api/v1/market/assets")
    assert response.status_code == 200
    assert response.json()["total_assets"] == 14


def test_market_prices_endpoint_honors_limit_and_orders_oldest_first(client):
    response = client.get("/api/v1/market/prices/AAPL?limit=2")
    assert response.status_code == 200
    payload = response.json()
    assert payload["records"] == 2
    dates = [row["date"] for row in payload["prices"]]
    assert dates == sorted(dates)


def test_unknown_market_ticker_returns_404(client):
    response = client.get("/api/v1/market/prices/UNKNOWN")
    assert response.status_code == 404
