
import numpy as np
import pandas as pd

from pathlib import Path


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PORTFOLIO_DIR = (
    PROJECT_ROOT / "data" / "processed" / "portfolio"
)

BACKTEST_DIR = PORTFOLIO_DIR / "backtest"

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "risk"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRADING_DAYS = 252

CONFIDENCE_LEVELS = [0.95, 0.99]

ROLLING_WINDOWS = [63, 252]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    daily_returns = pd.read_csv(
        BACKTEST_DIR / "daily_backtest_returns.csv",
        index_col=0,
        parse_dates=True
    ).sort_index()

    asset_returns = pd.read_csv(
        PORTFOLIO_DIR / "portfolio_returns.csv",
        index_col=0,
        parse_dates=True
    ).sort_index()

    weights = pd.read_csv(
        BACKTEST_DIR / "monthly_portfolio_weights.csv",
        parse_dates=["Rebalance_Date"]
    )

    if daily_returns.isna().any().any():
        raise ValueError("Missing portfolio returns detected.")

    if asset_returns.isna().any().any():
        raise ValueError("Missing asset returns detected.")

    return daily_returns, asset_returns, weights


# ============================================================
# HISTORICAL VAR AND CVAR
# ============================================================

def calculate_var_cvar(returns):

    results = []

    for strategy in returns.columns:

        series = returns[strategy].dropna()

        for confidence in CONFIDENCE_LEVELS:

            alpha = 1 - confidence

            return_quantile = series.quantile(alpha)

            var = -return_quantile

            tail_returns = series[
                series <= return_quantile
            ]

            cvar = -tail_returns.mean()

            results.append({
                "Strategy": strategy,
                "Confidence_Level": confidence,
                "Historical_VaR": var,
                "Historical_CVaR": cvar,
                "Tail_Observations": len(tail_returns)
            })

    return pd.DataFrame(results)


# ============================================================
# PARAMETRIC VAR
# ============================================================

def calculate_parametric_var(returns):

    results = []

    # Standard normal quantiles.
    z_scores = {
        0.95: 1.6448536269514722,
        0.99: 2.3263478740408408
    }

    for strategy in returns.columns:

        series = returns[strategy].dropna()

        mean = series.mean()
        volatility = series.std(ddof=1)

        for confidence, z_score in z_scores.items():

            # Positive number represents estimated loss.
            var = -(mean - z_score * volatility)

            results.append({
                "Strategy": strategy,
                "Confidence_Level": confidence,
                "Parametric_VaR": var
            })

    return pd.DataFrame(results)


# ============================================================
# ROLLING VOLATILITY AND DRAWDOWN
# ============================================================

def calculate_rolling_risk(returns):

    records = []

    for strategy in returns.columns:

        series = returns[strategy].dropna()

        wealth = (1 + series).cumprod()

        running_peak = wealth.cummax()

        drawdown = wealth / running_peak - 1

        frame = pd.DataFrame(index=series.index)

        frame["Strategy"] = strategy
        frame["Daily_Return"] = series
        frame["Drawdown"] = drawdown

        for window in ROLLING_WINDOWS:

            frame[f"Rolling_Volatility_{window}D"] = (
                series.rolling(window).std()
                * np.sqrt(TRADING_DAYS)
            )

        records.append(frame.reset_index())

    return pd.concat(records, ignore_index=True)


# ============================================================
# HISTORICAL STRESS TESTING
# ============================================================

def calculate_stress_tests(returns):

    stress_periods = {
        "COVID_Crash": (
            "2020-02-19",
            "2020-03-23"
        ),
        "2022_Bear_Market": (
            "2022-01-03",
            "2022-12-30"
        )
    }

    results = []

    for period_name, (start_date, end_date) in stress_periods.items():

        period_returns = returns.loc[
            start_date:end_date
        ]

        if period_returns.empty:
            continue

        for strategy in returns.columns:

            series = period_returns[strategy].dropna()

            if series.empty:
                continue

            cumulative_return = (
                (1 + series).prod() - 1
            )

            worst_day = series.min()

            best_day = series.max()

            results.append({
                "Stress_Period": period_name,
                "Start_Date": start_date,
                "End_Date": end_date,
                "Strategy": strategy,
                "Observations": len(series),
                "Cumulative_Return": cumulative_return,
                "Worst_Daily_Return": worst_day,
                "Best_Daily_Return": best_day
            })

    return pd.DataFrame(results)


# ============================================================
# WORST DAILY LOSSES
# ============================================================

def calculate_worst_days(returns):

    records = []

    for strategy in returns.columns:

        worst = returns[strategy].dropna().nsmallest(10)

        for date, daily_return in worst.items():

            records.append({
                "Strategy": strategy,
                "Date": date,
                "Daily_Return": daily_return,
                "Daily_Loss_Percent": daily_return * 100
            })

    return pd.DataFrame(records)


# ============================================================
# COMPONENT RISK CONTRIBUTION
# ============================================================

def calculate_risk_contribution(
    asset_returns,
    weights
):

    results = []

    assets = asset_returns.columns.tolist()

    # Use the most recent 252 trading days.
    recent_returns = asset_returns.tail(TRADING_DAYS)

    if len(recent_returns) < TRADING_DAYS:
        raise ValueError(
            "Not enough observations for risk contribution."
        )

    covariance = (
        recent_returns.cov().to_numpy() * TRADING_DAYS
    )

    for strategy in [
        "Equal_Weight",
        "Minimum_Variance",
        "Maximum_Sharpe"
    ]:

        strategy_weights = weights[
            weights["Strategy"] == strategy
        ].sort_values("Rebalance_Date")

        if strategy_weights.empty:
            continue

        latest = strategy_weights.iloc[-1]

        portfolio_weights = latest[
            assets
        ].to_numpy(dtype=float)

        portfolio_variance = (
            portfolio_weights
            @ covariance
            @ portfolio_weights
        )

        portfolio_volatility = np.sqrt(
            max(portfolio_variance, 0)
        )

        if portfolio_volatility <= 0:
            continue

        marginal_contribution = (
            covariance @ portfolio_weights
        ) / portfolio_volatility

        component_contribution = (
            portfolio_weights
            * marginal_contribution
        )

        contribution_percentage = (
            component_contribution
            / portfolio_volatility
        )

        for i, asset in enumerate(assets):

            results.append({
                "Strategy": strategy,
                "Asset": asset,
                "Weight": portfolio_weights[i],
                "Component_Risk_Contribution": (
                    component_contribution[i]
                ),
                "Risk_Contribution_Percentage": (
                    contribution_percentage[i] * 100
                ),
                "Portfolio_Annualized_Volatility": (
                    portfolio_volatility
                )
            })

    return pd.DataFrame(results)


# ============================================================
# CONCENTRATION ANALYSIS
# ============================================================

def calculate_concentration(weights):

    results = []

    for strategy, group in weights.groupby("Strategy"):

        group = group.sort_values("Rebalance_Date")

        latest = group.iloc[-1]

        asset_weights = latest[
            [
                column for column in group.columns
                if column in group.columns
                and column not in [
                    "Rebalance_Date",
                    "Strategy",
                    "Turnover",
                    "Transaction_Cost"
                ]
            ]
        ].to_numpy(dtype=float)

        hhi = np.sum(asset_weights ** 2)

        results.append({
            "Strategy": strategy,
            "Latest_Rebalance_Date": latest["Rebalance_Date"],
            "Number_Of_Assets_Held": int(
                np.sum(asset_weights > 1e-6)
            ),
            "Largest_Asset_Weight": np.max(asset_weights),
            "Herfindahl_Index": hhi
        })

    return pd.DataFrame(results)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nPORTFOLIO RISK ANALYSIS")
    print("=" * 70)

    daily_returns, asset_returns, weights = load_data()

    print("\nPortfolio observations:", len(daily_returns))
    print("Asset observations:", len(asset_returns))

    # 1. Historical VaR and CVaR
    historical_risk = calculate_var_cvar(
        daily_returns
    )

    # 2. Parametric VaR
    parametric_risk = calculate_parametric_var(
        daily_returns
    )

    # 3. Rolling risk
    rolling_risk = calculate_rolling_risk(
        daily_returns
    )

    # 4. Stress tests
    stress_results = calculate_stress_tests(
        daily_returns
    )

    # 5. Worst trading days
    worst_days = calculate_worst_days(
        daily_returns
    )

    # 6. Component risk contribution
    risk_contribution = calculate_risk_contribution(
        asset_returns,
        weights
    )

    # 7. Concentration
    concentration = calculate_concentration(
        weights
    )

    # Save outputs
    historical_risk.to_csv(
        OUTPUT_DIR / "historical_var_cvar.csv",
        index=False
    )

    parametric_risk.to_csv(
        OUTPUT_DIR / "parametric_var.csv",
        index=False
    )

    rolling_risk.to_csv(
        OUTPUT_DIR / "rolling_risk_metrics.csv",
        index=False
    )

    stress_results.to_csv(
        OUTPUT_DIR / "historical_stress_tests.csv",
        index=False
    )

    worst_days.to_csv(
        OUTPUT_DIR / "worst_trading_days.csv",
        index=False
    )

    risk_contribution.to_csv(
        OUTPUT_DIR / "component_risk_contribution.csv",
        index=False
    )

    concentration.to_csv(
        OUTPUT_DIR / "portfolio_concentration.csv",
        index=False
    )

    # Display results
    print("\nHISTORICAL VAR AND CVAR:")
    print(historical_risk.round(5).to_string(index=False))

    print("\nPARAMETRIC VAR:")
    print(parametric_risk.round(5).to_string(index=False))

    print("\nHISTORICAL STRESS TESTS:")
    print(stress_results.round(5).to_string(index=False))

    print("\nCOMPONENT RISK CONTRIBUTION:")
    print(risk_contribution.round(4).to_string(index=False))

    print("\nPORTFOLIO CONCENTRATION:")
    print(concentration.round(4).to_string(index=False))

    print("\nOUTPUT FILES:")
    print("- historical_var_cvar.csv")
    print("- parametric_var.csv")
    print("- rolling_risk_metrics.csv")
    print("- historical_stress_tests.csv")
    print("- worst_trading_days.csv")
    print("- component_risk_contribution.csv")
    print("- portfolio_concentration.csv")

    print("\nPORTFOLIO RISK ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
