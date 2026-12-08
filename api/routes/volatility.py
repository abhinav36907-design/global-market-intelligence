
from pathlib import Path
from functools import lru_cache

import pandas as pd

from fastapi import APIRouter, HTTPException, Query


router = APIRouter(
    prefix="/api/v1/volatility",
    tags=["Volatility Forecasting"]
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VOLATILITY_DIR = PROJECT_ROOT / "data" / "processed" / "volatility"

REQUIRED_COLUMNS = [
    "Date",
    "target_end_date",
    "Asset",
    "Actual_Volatility",
    "XGBoost_Prediction",
    "Baseline_Prediction"
]


@lru_cache(maxsize=1)
def load_predictions():

    # Find the saved prediction CSV containing the required columns
    candidates = list(VOLATILITY_DIR.glob("*prediction*.csv"))

    for file_path in candidates:
        df = pd.read_csv(file_path)

        if all(column in df.columns for column in REQUIRED_COLUMNS):

            df["Date"] = pd.to_datetime(
                df["Date"], errors="raise"
            )

            df["target_end_date"] = pd.to_datetime(
                df["target_end_date"], errors="raise"
            )

            return df.sort_values(
                ["Asset", "Date"]
            ).reset_index(drop=True)

    raise HTTPException(
        status_code=500,
        detail=(
            "Could not find a volatility prediction CSV "
            "with the required columns."
        )
    )


def format_prediction(row):

    return {
        "prediction_date": row["Date"].date().isoformat(),
        "target_end_date": row["target_end_date"].date().isoformat(),
        "asset": row["Asset"],
        "actual_volatility": float(row["Actual_Volatility"]),
        "xgboost_prediction": float(row["XGBoost_Prediction"]),
        "baseline_prediction": float(row["Baseline_Prediction"])
    }


# 1. Latest available predictions for all assets
@router.get("/latest")
def get_latest_predictions():

    df = load_predictions()

    latest = (
        df.sort_values("Date")
        .groupby("Asset", as_index=False)
        .tail(1)
        .sort_values("Asset")
    )

    return {
        "data_status": "latest_available_saved_prediction",
        "total_assets": len(latest),
        "predictions": [
            format_prediction(row)
            for _, row in latest.iterrows()
        ]
    }


# 2. Latest available forecast for one asset
@router.get("/{ticker}")
def get_asset_forecast(ticker: str):

    df = load_predictions()

    asset_df = df[
        df["Asset"].str.upper() == ticker.upper()
    ]

    if asset_df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No volatility predictions found for {ticker.upper()}"
        )

    latest = asset_df.sort_values("Date").iloc[-1]

    return format_prediction(latest)


# 3. Historical forecasts for one asset
@router.get("/history/{ticker}")
def get_volatility_history(
    ticker: str,
    limit: int = Query(default=30, ge=1, le=1000)
):

    df = load_predictions()

    asset_df = df[
        df["Asset"].str.upper() == ticker.upper()
    ].sort_values("Date")

    if asset_df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No volatility history found for {ticker.upper()}"
        )

    asset_df = asset_df.tail(limit)

    return {
        "asset": ticker.upper(),
        "records_returned": len(asset_df),
        "history": [
            format_prediction(row)
            for _, row in asset_df.iterrows()
        ]
    }
