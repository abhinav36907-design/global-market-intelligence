from api.routes.regimes import router as regimes_router
from fastapi import FastAPI
from datetime import datetime, timezone
from api.routes.assets import router as assets_router
from api.routes.market import router as market_router
from api.routes.volatility import router as volatility_router
from api.routes.portfolios import router as portfolios_router
from api.routes.risk import router as risk_router

app = FastAPI(
    title="Global Market Intelligence API",
    description="API for market regime detection, volatility forecasting, portfolio analytics and risk management.",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "project": "Global Market Intelligence & Portfolio Management System",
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


app.include_router(market_router)
app.include_router(assets_router)
app.include_router(regimes_router)
app.include_router(volatility_router)
app.include_router(portfolios_router)
app.include_router(risk_router)