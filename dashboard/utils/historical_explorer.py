"""Point-in-time historical market analytics for the Streamlit dashboard.

All features and model fitting are restricted to observations on or before
selected_date. The regime shown for the selected date is an in-sample
classification from an expanding-window K-Means model fitted through that date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "spy_momentum_21d", "spy_momentum_63d", "spy_momentum_200d",
    "spy_volatility_21d", "spy_volatility_63d",
    "spy_distance_from_200dma", "spy_drawdown_252d",
    "equity_breadth_21d", "equity_median_momentum_21d",
    "equity_dispersion_21d", "gold_momentum_21d",
    "gold_relative_momentum_21d",
]
EQUITY_UNIVERSE = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "ASML", "TSM", "BABA", "SPY", "QQQ", "EFA", "EEM"]


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the project's market-regime feature definitions from prices."""
    prices = prices.sort_index().copy()
    returns = prices.pct_change(fill_method=None)
    f = pd.DataFrame(index=prices.index)
    spy = prices["SPY"]
    spy_ret = returns["SPY"]
    for period in (21, 63, 200):
        f[f"spy_momentum_{period}d"] = spy.pct_change(period)
    for period in (21, 63):
        f[f"spy_volatility_{period}d"] = spy_ret.rolling(period).std() * np.sqrt(252)
    f["spy_distance_from_200dma"] = spy / spy.rolling(200).mean() - 1
    f["spy_drawdown_252d"] = spy / spy.rolling(252, min_periods=1).max() - 1
    eq = prices[EQUITY_UNIVERSE].pct_change(21)
    f["equity_breadth_21d"] = eq.gt(0).mean(axis=1)
    f["equity_median_momentum_21d"] = eq.median(axis=1)
    f["equity_dispersion_21d"] = eq.std(axis=1)
    f["gold_momentum_21d"] = prices["GLD"].pct_change(21)
    f["gold_relative_momentum_21d"] = f["gold_momentum_21d"] - spy.pct_change(21)
    return f.replace([np.inf, -np.inf], np.nan).dropna()


def analyze_as_of(prices: pd.DataFrame, selected_date, asset: str = "SPY") -> dict:
    """Return market, regime, asset and equal-weight portfolio stats as of date."""
    prices = prices.sort_index()
    cutoff = pd.Timestamp(selected_date)
    prices = prices.loc[prices.index <= cutoff]
    if prices.empty:
        raise ValueError("No market observations exist on or before this date.")
    actual_date = prices.index[-1]
    features = build_features(prices)
    if features.empty or len(features) < 252:
        raise ValueError("At least 252 complete feature observations are required for regime fitting.")

    # Fit scaler and clustering model using only feature rows available by cutoff.
    x = features[FEATURE_COLUMNS]
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    model = KMeans(n_clusters=2, random_state=42, n_init=20, max_iter=500)
    labels = model.fit_predict(x_scaled)
    centroids = pd.DataFrame(model.cluster_centers_, columns=FEATURE_COLUMNS)
    lower_momentum_cluster = int(centroids["spy_momentum_63d"].idxmin())
    current_cluster = int(labels[-1])
    regime = "Lower-momentum regime" if current_cluster == lower_momentum_cluster else "Higher-momentum regime"

    row = features.iloc[-1]
    asset_returns = prices[asset].pct_change().dropna()
    asset_vol = asset_returns.tail(21).std() * np.sqrt(252)
    asset_momentum = prices[asset].pct_change(21).iloc[-1]
    asset_drawdown = prices[asset].iloc[-1] / prices[asset].tail(252).max() - 1

    # Transparent equal-weight, daily-rebalanced proxy across available tracked assets.
    returns = prices.pct_change(fill_method=None).dropna(how="all")
    returns = returns[[c for c in prices.columns if c in returns.columns]]
    portfolio_daily = returns.mean(axis=1, skipna=True).dropna()
    wealth = (1 + portfolio_daily).cumprod()
    annual_vol = portfolio_daily.std() * np.sqrt(252)
    sharpe = (portfolio_daily.mean() * 252) / annual_vol if annual_vol and np.isfinite(annual_vol) else np.nan
    years = len(portfolio_daily) / 252
    cagr = wealth.iloc[-1] ** (1 / years) - 1 if years > 0 and wealth.iloc[-1] > 0 else np.nan
    max_dd = (wealth / wealth.cummax() - 1).min()

    return {
        "as_of": actual_date,
        "requested_date": cutoff,
        "features": row,
        "regime": regime,
        "cluster_id": current_cluster,
        "feature_observations": len(features),
        "asset_price": float(prices[asset].iloc[-1]),
        "asset_momentum_21d": float(asset_momentum),
        "asset_volatility_21d": float(asset_vol),
        "asset_drawdown_252d": float(asset_drawdown),
        "portfolio_wealth": wealth,
        "portfolio_cagr": float(cagr),
        "portfolio_volatility": float(annual_vol),
        "portfolio_sharpe": float(sharpe),
        "portfolio_max_drawdown": float(max_dd),
        "prices_asof": prices,
        "portfolio_daily_returns": portfolio_daily,
    }
