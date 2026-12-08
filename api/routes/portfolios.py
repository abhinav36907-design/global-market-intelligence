
from pathlib import Path
from functools import lru_cache

import pandas as pd

from fastapi import APIRouter, HTTPException, Query
from typing import Optional


router = APIRouter(
    prefix="/api/v1/portfolios",
    tags=["Portfolio Intelligence"]
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PORTFOLIO_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "portfolio"
    / "backtest"
)


def load_csv(filename):
    file_path = PORTFOLIO_DIR / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Portfolio dataset not found: {filename}"
        )

    return pd.read_csv(file_path)


@lru_cache(maxsize=1)
def get_performance():
    return load_csv("backtest_performance.csv")


@lru_cache(maxsize=1)
def get_wealth():
    df = load_csv("portfolio_wealth.csv")
    df["Date"] = pd.to_datetime(df["Date"], errors="raise")
    return df.sort_values("Date").reset_index(drop=True)


@lru_cache(maxsize=1)
def get_returns():
    df = load_csv("daily_backtest_returns.csv")
    df["Date"] = pd.to_datetime(df["Date"], errors="raise")
    return df.sort_values("Date").reset_index(drop=True)


@lru_cache(maxsize=1)
def get_weights():
    df = load_csv("monthly_portfolio_weights.csv")
    df["Rebalance_Date"] = pd.to_datetime(
        df["Rebalance_Date"], errors="raise"
    )
    return df.sort_values("Rebalance_Date").reset_index(drop=True)


# 1. Portfolio performance comparison
@router.get("/performance")
def get_portfolio_performance():

    df = get_performance()

    return {
        "data_source": "walk_forward_backtest",
        "total_strategies": len(df),
        "performance": df.to_dict(orient="records")
    }


# 2. Portfolio wealth history
@router.get("/wealth")
def get_portfolio_wealth(
    strategy: Optional[str] = None,
    limit: int = Query(default=100, ge=1, le=2244)
):

    df = get_wealth()

    strategy_columns = [
        column for column in df.columns
        if column != "Date"
    ]

    if strategy:
        if strategy not in strategy_columns:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown strategy: {strategy}"
            )

        selected_columns = ["Date", strategy]
    else:
        selected_columns = df.columns.tolist()

    df = df[selected_columns].tail(limit)

    records = []

    for _, row in df.iterrows():

        record = {
            "date": row["Date"].date().isoformat()
        }

        for column in selected_columns:
            if column != "Date":
                record[column] = float(row[column])

        records.append(record)

    return {
        "records_returned": len(records),
        "strategy": strategy or "all",
        "wealth_history": records
    }


# 3. Daily portfolio returns
@router.get("/returns")
def get_portfolio_returns(
    strategy: Optional[str] = None,
    limit: int = Query(default=100, ge=1, le=2244)
):

    df = get_returns()

    strategy_columns = [
        column for column in df.columns
        if column != "Date"
    ]

    if strategy:
        if strategy not in strategy_columns:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown strategy: {strategy}"
            )

        selected_columns = ["Date", strategy]
    else:
        selected_columns = df.columns.tolist()

    df = df[selected_columns].tail(limit)

    records = []

    for _, row in df.iterrows():

        record = {
            "date": row["Date"].date().isoformat()
        }

        for column in selected_columns:
            if column != "Date":
                record[column] = float(row[column])

        records.append(record)

    return {
        "records_returned": len(records),
        "strategy": strategy or "all",
        "daily_returns": records
    }


# 4. Latest monthly asset allocation for a strategy
@router.get("/weights/{strategy}")
def get_latest_portfolio_weights(strategy: str):

    df = get_weights()

    strategy_df = df[
        df["Strategy"].str.lower() == strategy.lower()
    ]

    if strategy_df.empty:
        available = sorted(df["Strategy"].unique().tolist())

        raise HTTPException(
            status_code=404,
            detail={
                "message": f"Unknown strategy: {strategy}",
                "available_strategies": available
            }
        )

    latest = strategy_df.sort_values(
        "Rebalance_Date"
    ).iloc[-1]

    metadata_columns = [
        "Rebalance_Date",
        "Strategy",
        "Turnover",
        "Transaction_Cost"
    ]

    asset_columns = [
        column for column in df.columns
        if column not in metadata_columns
    ]

    allocations = [
        {
            "asset": asset,
            "weight": float(latest[asset])
        }
        for asset in asset_columns
    ]

    return {
        "strategy": latest["Strategy"],
        "rebalance_date": latest["Rebalance_Date"].date().isoformat(),
        "turnover": float(latest["Turnover"]),
        "transaction_cost": float(latest["Transaction_Cost"]),
        "allocations": allocations,
        "total_weight": sum(item["weight"] for item in allocations)
    }
