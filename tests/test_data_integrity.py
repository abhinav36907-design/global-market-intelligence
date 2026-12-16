"""Sanity checks for the processed datasets distributed with the project."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"


def test_market_prices_are_complete_positive_and_chronological():
    prices = pd.read_csv(DATA_DIR / "global_market_prices.csv", parse_dates=["Date"])
    asset_columns = [column for column in prices.columns if column != "Date"]

    assert len(asset_columns) == 14
    assert prices["Date"].is_monotonic_increasing
    assert prices["Date"].is_unique
    assert prices[asset_columns].notna().all().all()
    assert (prices[asset_columns] > 0).all().all()


def test_daily_returns_align_with_price_dates():
    prices = pd.read_csv(DATA_DIR / "global_market_prices.csv", parse_dates=["Date"])
    returns = pd.read_csv(DATA_DIR / "daily_returns.csv", parse_dates=["Date"])

    assert prices["Date"].equals(returns["Date"])
    values = returns.drop(columns="Date")
    assert values.isna().all(axis=1).sum() == 1
    assert values.isna().sum().sum() == values.shape[1]


def test_monthly_backtest_weights_are_valid():
    path = DATA_DIR / "portfolio" / "backtest" / "monthly_portfolio_weights.csv"
    weights = pd.read_csv(path)
    metadata = {"Rebalance_Date", "Strategy", "Turnover", "Transaction_Cost"}
    asset_columns = [column for column in weights.columns if column not in metadata]

    assert not weights.empty
    assert not weights.duplicated(["Rebalance_Date", "Strategy"]).any()
    assert np.allclose(weights[asset_columns].sum(axis=1), 1.0, atol=1e-6)
    assert ((weights[asset_columns] >= -1e-8) & (weights[asset_columns] <= 0.250001)).all().all()


def test_component_risk_contributions_reconcile_to_100_percent():
    contributions = pd.read_csv(DATA_DIR / "risk" / "component_risk_contribution.csv")
    totals = contributions.groupby("Strategy")["Risk_Contribution_Percentage"].sum()
    assert np.allclose(totals.to_numpy(), 100.0, atol=1e-5)


def test_volatility_train_test_split_has_no_target_window_overlap():
    volatility_dir = DATA_DIR / "volatility"
    train = pd.read_csv(volatility_dir / "volatility_train.csv", parse_dates=["Date", "target_end_date"])
    test = pd.read_csv(volatility_dir / "volatility_test.csv", parse_dates=["Date", "target_end_date"])
    predictions = pd.read_csv(volatility_dir / "volatility_predictions.csv", parse_dates=["Date", "target_end_date"])

    cutoff = pd.Timestamp("2025-01-31")
    assert train["target_end_date"].max() <= cutoff
    assert test["Date"].min() > cutoff
    assert set(train["Asset"].unique()) == set(test["Asset"].unique())
    assert len(predictions) == len(test)
    assert predictions[["Date", "target_end_date", "Asset"]].reset_index(drop=True).equals(
        test[["Date", "target_end_date", "Asset"]].reset_index(drop=True)
    )


def test_portable_xgboost_model_metadata_matches_21_day_horizon():
    import json

    metadata_path = PROJECT_ROOT / "data" / "models" / "volatility" / "xgboost_volatility_model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["forecast_horizon_trading_days"] == 21
    assert metadata["training_data_cutoff"] == "2025-01-31"
    assert len(metadata["feature_columns"]) == 27
