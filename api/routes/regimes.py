
from pathlib import Path
from functools import lru_cache

import pandas as pd

from fastapi import APIRouter, HTTPException, Query
from datetime import date
from typing import Optional


router = APIRouter(
    prefix="/api/v1/regimes",
    tags=["Market Regime Intelligence"]
)

# Resolve dataset paths independently of the terminal's working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGIME_DIR = PROJECT_ROOT / "data" / "processed" / "regime"


def load_csv(filename):
    file_path = REGIME_DIR / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Required regime dataset not found: {filename}"
        )

    return pd.read_csv(file_path)


@lru_cache(maxsize=1)
def get_regime_labels():
    df = load_csv("all_market_regime_labels.csv")
    df["Date"] = pd.to_datetime(df["Date"], errors="raise")
    return df.sort_values("Date").reset_index(drop=True)


@lru_cache(maxsize=1)
def get_regime_summary():
    return load_csv("final_regime_summary.csv")


@lru_cache(maxsize=1)
def get_transition_matrix():
    return load_csv("regime_transition_matrix.csv")


# 1. Latest available market regime
@router.get("/current")
def get_current_regime():

    df = get_regime_labels()

    if df.empty:
        raise HTTPException(
            status_code=404,
            detail="No regime data available"
        )

    latest = df.iloc[-1]

    return {
        "data_status": "latest_available_historical_observation",
        "date": latest["Date"].date().isoformat(),
        "regime": latest["Regime"],
        "cluster_id": int(latest["Cluster_ID"]),
        "spy_close": float(latest["SPY_Close"]),
        "spy_momentum_21d": float(latest["spy_momentum_21d"]),
        "spy_momentum_63d": float(latest["spy_momentum_63d"]),
        "spy_volatility_21d": float(latest["spy_volatility_21d"]),
        "spy_drawdown_252d": float(latest["spy_drawdown_252d"]),
        "equity_breadth_21d": float(latest["equity_breadth_21d"])
    }


# 2. Historical market regime classifications
@router.get("/history")
def get_regime_history(
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    limit: int = Query(default=100, ge=1, le=1000)
):

    df = get_regime_labels().copy()

    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=400,
            detail="start_date cannot be after end_date"
        )

    if start_date:
        df = df[df["Date"].dt.date >= start_date]

    if end_date:
        df = df[df["Date"].dt.date <= end_date]

    df = df.tail(limit)

    records = []

    for _, row in df.iterrows():
        records.append({
            "date": row["Date"].date().isoformat(),
            "cluster_id": int(row["Cluster_ID"]),
            "regime": row["Regime"],
            "spy_close": float(row["SPY_Close"]),
            "spy_momentum_21d": float(row["spy_momentum_21d"]),
            "spy_volatility_21d": float(row["spy_volatility_21d"])
        })

    return {
        "records_returned": len(records),
        "start_date": start_date.isoformat() if start_date else None,
        "end_date": end_date.isoformat() if end_date else None,
        "history": records
    }


# 3. Regime distribution and statistics
@router.get("/summary")
def get_regime_statistics():

    df = get_regime_summary()

    return {
        "total_observations": int(df["Observations"].sum()),
        "regimes": df.to_dict(orient="records")
    }


# 4. Historical regime transition probabilities
@router.get("/transitions")
def get_regime_transitions():

    df = get_transition_matrix()

    transitions = []

    for _, row in df.iterrows():

        transitions.append({
            "from_regime": row["Regime"],
            "probabilities": {
                "Bearish / High-risk": float(
                    row["Bearish / High-risk"]
                ),
                "Bullish / Lower-risk": float(
                    row["Bullish / Lower-risk"]
                )
            }
        })

    return {
        "description": "Historical regime transition probabilities",
        "transitions": transitions
    }
