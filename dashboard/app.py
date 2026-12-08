

import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd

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



# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Global Market Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 16px;
    border-radius: 10px;
    border: 1px solid #e6eaf0;
}

h1, h2, h3 {
    color: #17365d;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def get_dashboard_data():
    return load_dashboard_data()


data, missing, failed = get_dashboard_data()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🌍 Market Intelligence")

st.sidebar.caption("Global Market Regime & Portfolio Intelligence")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Market Overview",
        "Regime Intelligence",
        "Volatility Forecast",
        "Portfolio Intelligence",
        "Risk Analytics",
        "Asset Intelligence"
    ]
)

st.sidebar.divider()

st.sidebar.caption("Data period: December 2016 – December 2026")
st.sidebar.caption("Reporting currency: USD")


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def show_page_header(title, description):
    st.title(title)
    st.caption(description)
    st.divider()


def show_loading_errors():
    if missing or failed:
        st.warning("Some dashboard datasets could not be loaded.")

        for name, error in {**missing, **failed}.items():
            st.write(f"**{name}:** {error}")


# --------------------------------------------------
# MARKET OVERVIEW
# --------------------------------------------------

if page == "Market Overview":

    show_page_header(
        "🌍 Global Market Overview",
        "Historical market performance across equities, international assets and gold."
    )

    prices = data["market_prices"]
    metrics = data["performance_metrics"]

    latest_prices = prices.iloc[-1]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Tracked Assets", len(metrics))
    col2.metric("Latest SPY Price", f"${latest_prices['SPY']:.2f}")
    col3.metric("Latest QQQ Price", f"${latest_prices['QQQ']:.2f}")
    col4.metric("Latest Gold ETF (GLD)", f"${latest_prices['GLD']:.2f}")

    st.subheader("Asset Price History")
    st.plotly_chart(
        market_price_chart(prices),
        use_container_width=True
    )

    st.subheader("Historical Asset Performance")

    display_metrics = metrics.sort_values(
        "Annualized_Return_%",
        ascending=False
    )

    st.dataframe(
        display_metrics,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Asset Correlation")

    st.plotly_chart(
        correlation_heatmap(data["correlation_matrix"]),
        use_container_width=True
    )


# --------------------------------------------------
# REGIME INTELLIGENCE
# --------------------------------------------------

elif page == "Regime Intelligence":

    show_page_header(
        "🧠 Market Regime Intelligence",
        "Unsupervised K-Means classification of historical market conditions."
    )

    regimes = data["regime_labels"].copy()
    summary = data["regime_summary"]

    latest = regimes.iloc[-1]

    col1, col2, col3 = st.columns(3)

    col1.metric("Current Classified Regime", latest["Regime"])
    col2.metric("SPY Price", f"${latest['SPY_Close']:.2f}")
    col3.metric(
        "21-Day SPY Momentum",
        f"{latest['spy_momentum_21d']:.2%}"
    )

    st.info(
        "The latest label is a historical model classification, "
        "not a prediction of future market performance."
    )

    st.subheader("Market Regime Timeline")

    st.plotly_chart(
        regime_price_chart(regimes),
        use_container_width=True
    )

    st.subheader("Regime Distribution")
    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Regime Transition Probabilities")

    st.dataframe(
        data["regime_transitions"],
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# VOLATILITY FORECAST
# --------------------------------------------------

elif page == "Volatility Forecast":

    show_page_header(
        "📈 Volatility Forecasting",
        "XGBoost-based forecasts of forward 21-trading-day realized volatility."
    )

    predictions = data["volatility_predictions"]

    assets = sorted(predictions["Asset"].dropna().unique())

    selected_asset = st.selectbox(
        "Select Asset",
        assets,
        index=assets.index("AAPL") if "AAPL" in assets else 0
    )

    asset_data = predictions[
        predictions["Asset"] == selected_asset
    ].copy()

    latest = asset_data.sort_values("Date").iloc[-1]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Actual Volatility",
        f"{latest['Actual_Volatility']:.2%}"
    )

    col2.metric(
        "XGBoost Forecast",
        f"{latest['XGBoost_Prediction']:.2%}"
    )

    col3.metric(
        "Baseline Forecast",
        f"{latest['Baseline_Prediction']:.2%}"
    )

    st.plotly_chart(
        volatility_forecast_chart(predictions, selected_asset),
        use_container_width=True
    )

    st.subheader("Model Comparison")

    st.dataframe(
        data["volatility_comparison"],
        use_container_width=True
    )

    st.subheader("Feature Importance")

    importance = data["volatility_importance"].sort_values(
        "Importance",
        ascending=True
    )

    st.bar_chart(
        importance.set_index("Feature")["Importance"],
        horizontal=True
    )


# --------------------------------------------------
# PORTFOLIO INTELLIGENCE
# --------------------------------------------------

elif page == "Portfolio Intelligence":

    show_page_header(
        "💼 Portfolio Intelligence",
        "Walk-forward portfolio backtesting and strategy comparison."
    )

    performance = data["portfolio_performance"]

    best_strategy = performance.loc[
        performance["CAGR"].idxmax()
    ]

    lowest_risk = performance.loc[
        performance["Annualized_Volatility"].idxmin()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best Historical CAGR",
        f"{best_strategy['CAGR']:.2%}",
        best_strategy["Strategy"]
    )

    col2.metric(
        "Lowest Historical Volatility",
        f"{lowest_risk['Annualized_Volatility']:.2%}",
        lowest_risk["Strategy"]
    )

    col3.metric(
        "Strategies Compared",
        len(performance)
    )

    st.subheader("Portfolio Wealth Comparison")

    st.plotly_chart(
        portfolio_wealth_chart(data["portfolio_wealth"]),
        use_container_width=True
    )

    st.subheader("Portfolio Performance Metrics")

    st.plotly_chart(
        portfolio_performance_chart(performance),
        use_container_width=True
    )

    st.plotly_chart(
        portfolio_sharpe_chart(performance),
        use_container_width=True
    )

    st.dataframe(
        performance,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Portfolio Concentration")

    st.dataframe(
        data["portfolio_concentration"],
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# RISK ANALYTICS
# --------------------------------------------------

elif page == "Risk Analytics":

    show_page_header(
        "🛡️ Portfolio Risk Analytics",
        "Value at Risk, Expected Shortfall, stress testing and risk attribution."
    )

    var_data = data["historical_var_cvar"]

    confidence = st.selectbox(
        "VaR Confidence Level",
        [0.95, 0.99],
        format_func=lambda x: f"{x:.0%}"
    )

    st.plotly_chart(
        risk_comparison_chart(var_data, confidence),
        use_container_width=True
    )

    st.subheader("Historical VaR and CVaR")

    st.dataframe(
        var_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Rolling Risk Metrics")

    rolling = data["rolling_risk"]

    strategy = st.selectbox(
        "Select Portfolio Strategy",
        sorted(rolling["Strategy"].unique())
    )

    selected_risk = rolling[
        rolling["Strategy"] == strategy
    ]

    st.line_chart(
        selected_risk.set_index("Date")[
            ["Rolling_Volatility_63D", "Rolling_Volatility_252D"]
        ]
    )

    st.subheader("Historical Stress Tests")

    st.dataframe(
        data["stress_tests"],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Component Risk Contribution")

    st.dataframe(
        data["risk_contribution"],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("VaR Backtesting Results")

    st.dataframe(
        data["var_backtest"],
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "Historical risk estimates and backtest results are not "
        "guarantees of future portfolio losses."
    )


# --------------------------------------------------
# ASSET INTELLIGENCE
# --------------------------------------------------

elif page == "Asset Intelligence":

    show_page_header(
        "🎯 Individual Asset Intelligence",
        "Asset-level returns, volatility and risk characteristics."
    )

    assets = data["asset_summary"]

    selected_asset = st.selectbox(
        "Select Asset",
        sorted(assets["Asset"].unique())
    )

    asset = assets[
        assets["Asset"] == selected_asset
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Annualized Return",
        f"{asset['Annualized_Return']:.2%}"
    )

    col2.metric(
        "Annualized Volatility",
        f"{asset['Annualized_Volatility']:.2%}"
    )

    col3.metric(
        "Daily Mean Return",
        f"{asset['Daily_Mean_Return']:.3%}"
    )

    st.write(f"**Asset Category:** {asset['Asset_Type']}")

    prices = data["market_prices"][["Date", selected_asset]]

    st.subheader(f"{selected_asset} Historical Price")

    fig = market_price_chart(prices)

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Complete Asset Statistics")

    st.dataframe(
        assets.sort_values(
            "Annualized_Return",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Global Market Regime & Portfolio Intelligence | "
    "Historical analysis, forecasting and risk analytics | "
    "Reporting currency: USD"
)

show_loading_errors()
