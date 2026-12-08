
from dashboard.utils.data_loader import load_dashboard_data

from dashboard.components.charts import (
    market_price_chart,
    portfolio_wealth_chart,
    correlation_heatmap,
    portfolio_performance_chart,
    portfolio_sharpe_chart,
    risk_comparison_chart,
    regime_price_chart,
    volatility_forecast_chart
)

data, missing, failed = load_dashboard_data()

print("TESTING DASHBOARD CHARTS")
print("=" * 60)

tests = {
    "Market prices": lambda: market_price_chart(data["market_prices"]),
    "Portfolio wealth": lambda: portfolio_wealth_chart(data["portfolio_wealth"]),
    "Correlation": lambda: correlation_heatmap(data["correlation_matrix"]),
    "Portfolio performance": lambda: portfolio_performance_chart(data["portfolio_performance"]),
    "Sharpe ratio": lambda: portfolio_sharpe_chart(data["portfolio_performance"]),
    "Historical risk": lambda: risk_comparison_chart(data["historical_var_cvar"]),
    "Market regimes": lambda: regime_price_chart(data["regime_labels"]),
    "Volatility forecast": lambda: volatility_forecast_chart(
        data["volatility_predictions"], "AAPL"
    ),
}

for name, test in tests.items():
    try:
        figure = test()
        print(f"PASS: {name} | Traces: {len(figure.data)}")
    except Exception as error:
        print(f"FAIL: {name} | {error}")

print("=" * 60)
print("CHART TESTING COMPLETED")
