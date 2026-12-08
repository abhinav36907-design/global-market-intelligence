
from pathlib import Path
from functools import lru_cache

import pandas as pd

from fastapi import APIRouter, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from typing import Optional


router = APIRouter(
    prefix="/api/v1/risk",
    tags=["Risk Analytics"]
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RISK_DIR = PROJECT_ROOT / "data" / "processed" / "risk"


def load_csv(filename, subfolder=None):

    folder = RISK_DIR

    if subfolder:
        folder = folder / subfolder

    file_path = folder / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Risk dataset not found: {filename}"
        )

    return pd.read_csv(file_path)


def filter_strategy(df, strategy):

    if strategy is None:
        return df

    filtered = df[
        df["Strategy"].str.lower() == strategy.lower()
    ]

    if filtered.empty:
        available = sorted(df["Strategy"].unique().tolist())

        raise HTTPException(
            status_code=404,
            detail={
                "message": f"Unknown strategy: {strategy}",
                "available_strategies": available
            }
        )

    return filtered


def filter_confidence(df, confidence_level):

    if confidence_level is None:
        return df

    filtered = df[
        (df["Confidence_Level"] - confidence_level).abs() < 0.000001
    ]

    if filtered.empty:
        raise HTTPException(
            status_code=404,
            detail="No results for the requested confidence level"
        )

    return filtered


@lru_cache(maxsize=1)
def get_historical_var():
    return load_csv("historical_var_cvar.csv")


@lru_cache(maxsize=1)
def get_parametric_var():
    return load_csv("parametric_var.csv")


@lru_cache(maxsize=1)
def get_stress_tests():
    return load_csv("historical_stress_tests.csv")


@lru_cache(maxsize=1)
def get_risk_contributions():
    return load_csv("component_risk_contribution.csv")


@lru_cache(maxsize=1)
def get_concentration():
    return load_csv("portfolio_concentration.csv")


@lru_cache(maxsize=1)
def get_var_backtest():
    return load_csv(
        "var_backtest_summary.csv",
        subfolder="var_backtest"
    )


# 1. Historical VaR and CVaR
@router.get("/historical-var")
def historical_var(
    strategy: Optional[str] = None,
    confidence_level: Optional[float] = Query(
        default=None,
        ge=0.90,
        le=0.999
    )
):

    df = get_historical_var().copy()

    df = filter_strategy(df, strategy)
    df = filter_confidence(df, confidence_level)

    return {
        "risk_measure": "Historical VaR and CVaR",
        "observations": len(df),
        "results": jsonable_encoder(
            df.to_dict(orient="records")
        )
    }


# 2. Parametric VaR
@router.get("/parametric-var")
def parametric_var(
    strategy: Optional[str] = None,
    confidence_level: Optional[float] = Query(
        default=None,
        ge=0.90,
        le=0.999
    )
):

    df = get_parametric_var().copy()

    df = filter_strategy(df, strategy)
    df = filter_confidence(df, confidence_level)

    return {
        "risk_measure": "Parametric VaR",
        "observations": len(df),
        "results": jsonable_encoder(
            df.to_dict(orient="records")
        )
    }


# 3. Historical stress tests
@router.get("/stress-tests")
def stress_tests(
    strategy: Optional[str] = None
):

    df = get_stress_tests().copy()

    df = filter_strategy(df, strategy)

    return {
        "risk_measure": "Historical stress testing",
        "observations": len(df),
        "results": jsonable_encoder(
            df.to_dict(orient="records")
        )
    }


# 4. Component risk contribution
@router.get("/contributions")
def risk_contributions(
    strategy: Optional[str] = None
):

    df = get_risk_contributions().copy()

    df = filter_strategy(df, strategy)

    return {
        "risk_measure": "Component risk contribution",
        "observations": len(df),
        "results": jsonable_encoder(
            df.to_dict(orient="records")
        )
    }


# 5. Portfolio concentration
@router.get("/concentration")
def portfolio_concentration(
    strategy: Optional[str] = None
):

    df = get_concentration().copy()

    df = filter_strategy(df, strategy)

    return {
        "risk_measure": "Portfolio concentration",
        "observations": len(df),
        "results": jsonable_encoder(
            df.to_dict(orient="records")
        )
    }


# 6. VaR backtesting and Kupiec validation
@router.get("/var-backtest")
def var_backtest(
    strategy: Optional[str] = None,
    confidence_level: Optional[float] = Query(
        default=None,
        ge=0.90,
        le=0.999
    )
):

    df = get_var_backtest().copy()

    df = filter_strategy(df, strategy)
    df = filter_confidence(df, confidence_level)

    return {
        "risk_measure": "Historical VaR backtesting",
        "validation_method": "Kupiec Proportion of Failures test",
        "significance_level": 0.05,
        "results": jsonable_encoder(
            df.to_dict(orient="records")
        )
    }
