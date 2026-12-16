"""Unit tests for dashboard Plotly chart builders."""

import pytest

from dashboard.utils.data_loader import load_dashboard_data
from dashboard.components.charts import (
    market_price_chart,
    portfolio_wealth_chart,
    correlation_heatmap,
    portfolio_performance_chart,
    portfolio_sharpe_chart,
    risk_comparison_chart,
    regime_price_chart,
    volatility_forecast_chart,
)

DATA, MISSING, FAILED = load_dashboard_data()


@pytest.mark.parametrize(
    ("chart_name", "builder"),
    [
        ("Market prices", lambda: market_price_chart(DATA["market_prices"])),
        ("Portfolio wealth", lambda: portfolio_wealth_chart(DATA["portfolio_wealth"])),
        ("Correlation", lambda: correlation_heatmap(DATA["correlation_matrix"])),
        ("Portfolio performance", lambda: portfolio_performance_chart(DATA["portfolio_performance"])),
        ("Sharpe ratio", lambda: portfolio_sharpe_chart(DATA["portfolio_performance"])),
        ("Historical risk", lambda: risk_comparison_chart(DATA["historical_var_cvar"])),
        ("Market regimes", lambda: regime_price_chart(DATA["regime_labels"])),
        ("Volatility forecast", lambda: volatility_forecast_chart(DATA["volatility_predictions"], "AAPL")),
    ],
)
def test_chart_builders_return_plotly_figures(chart_name, builder):
    assert not MISSING, f"Missing dashboard datasets: {MISSING}"
    assert not FAILED, f"Failed dashboard datasets: {FAILED}"
    figure = builder()
    assert figure is not None, f"{chart_name} returned no figure"
    assert hasattr(figure, "data"), f"{chart_name} did not return a Plotly figure"
    assert len(figure.data) > 0, f"{chart_name} returned an empty figure"
