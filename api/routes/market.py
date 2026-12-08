
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import select, desc

from api.database.connection import get_db
from api.database.models import MarketPrice

router = APIRouter(
    prefix="/api/v1/market",
    tags=["Market Data"]
)


@router.get("/assets")
def get_assets(db: Session = Depends(get_db)):

    tickers = db.execute(
        select(MarketPrice.ticker)
        .distinct()
        .order_by(MarketPrice.ticker)
    ).scalars().all()

    return {
        "total_assets": len(tickers),
        "assets": tickers
    }


@router.get("/prices/{ticker}")
def get_market_prices(
    ticker: str,
    limit: int = Query(default=30, ge=1, le=1000),
    db: Session = Depends(get_db)
):

    ticker = ticker.upper()

    prices = db.execute(
        select(MarketPrice)
        .where(MarketPrice.ticker == ticker)
        .order_by(desc(MarketPrice.date))
        .limit(limit)
    ).scalars().all()

    if not prices:
        raise HTTPException(
            status_code=404,
            detail=f"No market data found for {ticker}"
        )

    return {
        "ticker": ticker,
        "records": len(prices),
        "prices": [
            {
                "date": price.date.isoformat(),
                "close_price": float(price.close_price)
            }
            for price in reversed(prices)
        ]
    }
