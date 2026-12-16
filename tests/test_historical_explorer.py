from pathlib import Path

import pandas as pd

from dashboard.utils.historical_explorer import analyze_as_of, build_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_prices():
    return (
        pd.read_csv(PROJECT_ROOT / "data/processed/global_market_prices.csv", parse_dates=["Date"])
        .set_index("Date")
        .sort_index()
    )


def test_historical_date_uses_last_available_session():
    result = analyze_as_of(load_prices(), "2024-06-08", "SPY")
    assert result["as_of"] == pd.Timestamp("2024-06-07")
    assert result["requested_date"] == pd.Timestamp("2024-06-08")


def test_historical_outputs_do_not_include_future_prices():
    prices = load_prices()
    result = analyze_as_of(prices, "2024-06-08", "SPY")
    assert result["prices_asof"].index.max() == pd.Timestamp("2024-06-07")
    assert result["portfolio_daily_returns"].index.max() <= pd.Timestamp("2024-06-07")


def test_feature_builder_returns_expected_feature_set():
    features = build_features(load_prices().loc[:"2024-06-07"])
    expected = {
        "spy_momentum_21d", "spy_momentum_63d", "spy_momentum_200d",
        "spy_volatility_21d", "spy_volatility_63d", "spy_distance_from_200dma",
        "spy_drawdown_252d", "equity_breadth_21d", "equity_median_momentum_21d",
        "equity_dispersion_21d", "gold_momentum_21d", "gold_relative_momentum_21d",
    }
    assert set(features.columns) == expected
    assert features.index.max() <= pd.Timestamp("2024-06-07")


def test_future_price_changes_do_not_change_past_analysis():
    prices = load_prices()
    baseline = analyze_as_of(prices, "2024-06-08", "SPY")

    altered = prices.copy()
    future_rows = altered.index > pd.Timestamp("2024-06-07")
    altered.loc[future_rows, :] = altered.loc[future_rows, :] * 1.75
    changed_future = analyze_as_of(altered, "2024-06-08", "SPY")

    assert changed_future["as_of"] == baseline["as_of"]
    assert changed_future["regime"] == baseline["regime"]
    assert changed_future["asset_price"] == baseline["asset_price"]
    assert changed_future["asset_momentum_21d"] == baseline["asset_momentum_21d"]
