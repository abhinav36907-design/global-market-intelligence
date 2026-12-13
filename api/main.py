from api.routes.regimes import router as regimes_router
from fastapi import FastAPI
from datetime import datetime, timezone
from api.routes.assets import router as assets_router
from api.routes.market import router as market_router
from api.routes.volatility import router as volatility_router
from api.routes.portfolios import router as portfolios_router
from api.routes.risk import router as risk_router
from sqlalchemy import text
from api.database.connection import engine

app = FastAPI(
    title="Global Market Intelligence API",
    description="API for market regime detection, volatility forecasting, portfolio analytics and risk management.",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "project": "Global Market Regime & Portfolio Intelligence",
        "message": "Backend API is running",
        "version": "1.0.0",
        "documentation": "/docs"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Global Market Intelligence API",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

@app.get("/db-check")
def database_check():
    try:
        with engine.connect() as connection:
            count = connection.execute(
                text("SELECT COUNT(*) FROM assets")
            ).scalar_one()

        return {
            "database_connected": True,
            "database": "PostgreSQL",
            "assets_count": count
        }

    except Exception as e:
        return {
            "database_connected": False,
            "error_type": type(e).__name__
        }

app.include_router(market_router)
app.include_router(assets_router)
app.include_router(regimes_router)
app.include_router(volatility_router)
app.include_router(portfolios_router)
app.include_router(risk_router)