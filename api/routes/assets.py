
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import select

from api.database.connection import get_db
from api.database.models import Asset

router = APIRouter(
    prefix="/api/v1/assets",
    tags=["Asset Intelligence"]
)


@router.get("/")
def get_all_assets(db: Session = Depends(get_db)):

    assets = db.execute(
        select(Asset).order_by(Asset.ticker)
    ).scalars().all()

    return {
        "total_assets": len(assets),
        "assets": [
            {
                "ticker": asset.ticker,
                "asset_name": asset.asset_name,
                "asset_type": asset.asset_type,
                "exchange": asset.exchange
            }
            for asset in assets
        ]
    }


@router.get("/{ticker}")
def get_asset_details(
    ticker: str,
    db: Session = Depends(get_db)
):

    asset = db.execute(
        select(Asset).where(
            Asset.ticker == ticker.upper()
        )
    ).scalar_one_or_none()

    if asset is None:
        raise HTTPException(
            status_code=404,
            detail=f"Asset {ticker.upper()} not found"
        )

    return {
        "ticker": asset.ticker,
        "asset_name": asset.asset_name,
        "asset_type": asset.asset_type,
        "exchange": asset.exchange
    }
