
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def market_price_chart(df):
    data = df.copy()
    data["Date"] = pd.to_datetime(data["Date"])

    fig = px.line(
        data,
        x="Date",
        y=[c for c in data.columns if c != "Date"],
        title="Global Asset Price History",
        labels={"value": "Adjusted Price (USD)", "variable": "Asset"}
    )

    fig.update_layout(
        hovermode="x unified",
        template="plotly_white",
        height=500
    )
    return fig


def portfolio_wealth_chart(df):
    data = df.copy()
    data["Date"] = pd.to_datetime(data["Date"])

    fig = px.line(
        data,
        x="Date",
        y=[c for c in data.columns if c != "Date"],
        title="Portfolio Growth Comparison",
        labels={"value": "Portfolio Value ($)", "variable": "Strategy"}
    )

    fig.update_layout(
        hovermode="x unified",
        template="plotly_white",
        height=450
    )
    return fig


def correlation_heatmap(df):
    data = df.copy()

    if "Unnamed: 0" in data.columns:
        data = data.set_index("Unnamed: 0")

    data = data.apply(pd.to_numeric)

    fig = px.imshow(
        data,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Asset Correlation Matrix"
    )

    fig.update_layout(
        template="plotly_white",
        height=650
    )
    return fig


def portfolio_performance_chart(df):
    data = df.copy()

    fig = go.Figure()

    for metric in ["CAGR", "Annualized_Volatility", "Maximum_Drawdown"]:
        fig.add_trace(
            go.Bar(
                x=data["Strategy"],
                y=data[metric],
                name=metric,
                hovertemplate="%{x}<br>%{y:.2%}<extra></extra>"
            )
        )

    fig.update_layout(
        title="Portfolio Return, Volatility and Drawdown",
        barmode="group",
        yaxis_tickformat=".0%",
        template="plotly_white",
        height=450
    )
    return fig


def portfolio_sharpe_chart(df):
    data = df.copy()

    fig = px.bar(
        data,
        x="Strategy",
        y="Sharpe_Ratio",
        title="Portfolio Sharpe Ratio Comparison",
        text_auto=".3f"
    )

    fig.update_layout(
        template="plotly_white",
        height=400
    )
    return fig


def risk_comparison_chart(df, confidence_level=0.95):
    data = df.copy()

    data = data[
        data["Confidence_Level"] == confidence_level
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=data["Strategy"],
            y=data["Historical_VaR"],
            name="Historical VaR"
        )
    )

    fig.add_trace(
        go.Bar(
            x=data["Strategy"],
            y=data["Historical_CVaR"],
            name="Historical CVaR"
        )
    )

    fig.update_layout(
        title=f"Historical VaR and CVaR ({confidence_level:.0%})",
        barmode="group",
        yaxis_tickformat=".1%",
        template="plotly_white",
        height=450
    )
    return fig


def regime_price_chart(df):
    data = df.copy()
    data["Date"] = pd.to_datetime(data["Date"])

    fig = px.scatter(
        data,
        x="Date",
        y="SPY_Close",
        color="Regime",
        title="SPY Price Across Market Regimes",
        labels={"SPY_Close": "SPY Price (USD)"}
    )

    fig.update_layout(
        template="plotly_white",
        height=450
    )
    return fig


def volatility_forecast_chart(df, asset):
    data = df[df["Asset"] == asset].copy()
    data["Date"] = pd.to_datetime(data["Date"])

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=data["Date"],
            y=data["Actual_Volatility"],
            name="Actual Volatility",
            mode="lines"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=data["Date"],
            y=data["XGBoost_Prediction"],
            name="XGBoost Forecast",
            mode="lines"
        )
    )

    fig.update_layout(
        title=f"{asset} - Actual vs Forecast Volatility",
        yaxis_tickformat=".0%",
        hovermode="x unified",
        template="plotly_white",
        height=450
    )
    return fig
