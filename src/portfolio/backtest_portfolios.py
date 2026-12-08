
import numpy as np
import pandas as pd
import yaml

from pathlib import Path
from scipy.optimize import minimize


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

PORTFOLIO_DIR = (
    PROJECT_ROOT / "data" / "processed" / "portfolio"
)

OUTPUT_DIR = PORTFOLIO_DIR / "backtest"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 252
MAX_WEIGHT = 0.25
TRANSACTION_COST = 0.001


# ============================================================
# LOAD DATA
# ============================================================

def load_config():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_returns():

    returns = pd.read_csv(
        PORTFOLIO_DIR / "portfolio_returns.csv",
        index_col=0,
        parse_dates=True
    )

    returns = returns.sort_index()

    if returns.isna().any().any():
        raise ValueError("Missing returns detected.")

    return returns


# ============================================================
# OPTIMIZATION
# ============================================================

def portfolio_volatility(weights, covariance):

    variance = weights @ covariance @ weights

    return np.sqrt(max(variance, 0))


def negative_sharpe(
    weights,
    mean_returns,
    covariance,
    risk_free_rate
):

    expected_return = weights @ mean_returns

    volatility = portfolio_volatility(
        weights,
        covariance
    )

    if volatility <= 0:
        return 1e10

    return -(
        (expected_return - risk_free_rate)
        / volatility
    )


def optimize_weights(
    historical_returns,
    risk_free_rate
):

    assets = historical_returns.columns.tolist()

    n_assets = len(assets)

    mean_returns = (
        historical_returns.mean().to_numpy() * 252
    )

    covariance = (
        historical_returns.cov().to_numpy() * 252
    )

    covariance += np.eye(n_assets) * 1e-8

    initial_weights = np.repeat(
        1 / n_assets,
        n_assets
    )

    bounds = tuple(
        (0, MAX_WEIGHT)
        for _ in range(n_assets)
    )

    constraints = [{
        "type": "eq",
        "fun": lambda weights: np.sum(weights) - 1
    }]

    min_result = minimize(
        lambda weights: (
            weights @ covariance @ weights
        ),
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 2000, "ftol": 1e-10}
    )

    max_result = minimize(
        negative_sharpe,
        initial_weights,
        args=(
            mean_returns,
            covariance,
            risk_free_rate
        ),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 2000, "ftol": 1e-10}
    )

    if not min_result.success:
        raise RuntimeError(min_result.message)

    if not max_result.success:
        raise RuntimeError(max_result.message)

    return {
        "Equal_Weight": initial_weights,
        "Minimum_Variance": min_result.x,
        "Maximum_Sharpe": max_result.x
    }


# ============================================================
# MONTHLY REBALANCING WITH DAILY WEIGHT DRIFT
# ============================================================

def run_backtest(returns, risk_free_rate):

    assets = returns.columns.tolist()

    strategies = [
        "Equal_Weight",
        "Minimum_Variance",
        "Maximum_Sharpe"
    ]

    rebalance_dates = (
        returns.groupby(
            returns.index.to_period("M")
        ).head(1).index
    )

    # Track actual portfolio weights after daily market movements.
    current_weights = {
        strategy: None
        for strategy in strategies
    }

    daily_records = []
    weight_records = []

    for date_index, rebalance_date in enumerate(rebalance_dates):

        position = returns.index.get_loc(rebalance_date)

        if position < LOOKBACK:
            continue

        # Historical data strictly before rebalance date.
        historical_returns = returns.iloc[
            position - LOOKBACK:position
        ]

        target_weights = optimize_weights(
            historical_returns,
            risk_free_rate
        )

        if date_index + 1 < len(rebalance_dates):

            next_rebalance_date = rebalance_dates[
                date_index + 1
            ]

            end_position = returns.index.get_loc(
                next_rebalance_date
            )

        else:

            end_position = len(returns)

        holding_period = returns.iloc[
            position:end_position
        ]

        for strategy in strategies:

            target = target_weights[strategy].copy()

            previous = current_weights[strategy]

            if previous is None:

                # Initial deployment from cash.
                turnover = 1.0

            else:

                # One-way turnover: half the absolute
                # change in portfolio weights.
                turnover = 0.5 * np.abs(
                    target - previous
                ).sum()

            cost = turnover * TRANSACTION_COST

            # Execute trades and establish new target weights.
            weights = target.copy()

            weight_records.append({
                "Rebalance_Date": rebalance_date,
                "Strategy": strategy,
                "Turnover": turnover,
                "Transaction_Cost": cost,
                **{
                    asset: weight
                    for asset, weight in zip(assets, target)
                }
            })

            # Process every daily return in the holding period.
            for day_position, (date, asset_returns) in enumerate(
                holding_period.iterrows()
            ):

                asset_returns = asset_returns.to_numpy(
                    dtype=float
                )

                # Calculate gross portfolio return using
                # the weights actually held at the start
                # of this trading day.
                gross_return = weights @ asset_returns

                # Deduct transaction cost only on rebalance day.
                if day_position == 0:

                    net_return = (
                        (1 + gross_return) * (1 - cost) - 1
                    )

                else:

                    net_return = gross_return

                daily_records.append({
                    "Date": date,
                    "Strategy": strategy,
                    "Gross_Return": gross_return,
                    "Net_Return": net_return,
                    "Transaction_Cost": (
                        cost if day_position == 0 else 0.0
                    )
                })

                # Allow portfolio weights to drift after
                # each day's market returns.
                asset_values = weights * (1 + asset_returns)

                total_value = asset_values.sum()

                if total_value <= 0:
                    raise ValueError(
                        "Portfolio value became non-positive."
                    )

                weights = asset_values / total_value

            # Carry the actual drifted weights forward
            # to the next monthly rebalance.
            current_weights[strategy] = weights.copy()

    daily_df = pd.DataFrame(daily_records)

    weights_df = pd.DataFrame(weight_records)

    if daily_df.empty:
        raise ValueError("Backtest generated no observations.")

    return daily_df, weights_df


# ============================================================
# PERFORMANCE METRICS
# ============================================================

def calculate_performance(
    daily_returns,
    risk_free_rate
):

    daily_returns = daily_returns.dropna()

    wealth = (1 + daily_returns).cumprod()

    wealth_with_initial = pd.concat([
        pd.Series([1.0]),
        wealth.reset_index(drop=True)
    ], ignore_index=True)

    running_peak = wealth_with_initial.cummax()

    drawdown = (
        wealth_with_initial / running_peak - 1
    )

    n = len(daily_returns)

    total_return = wealth.iloc[-1] - 1

    cagr = (
        wealth.iloc[-1] ** (252 / n) - 1
    )

    annualized_volatility = (
        daily_returns.std(ddof=1) * np.sqrt(252)
    )

    daily_rf = (
        (1 + risk_free_rate) ** (1 / 252) - 1
    )

    excess_returns = daily_returns - daily_rf

    sharpe = (
        excess_returns.mean()
        / daily_returns.std(ddof=1)
        * np.sqrt(252)
    )

    downside = np.minimum(
        excess_returns.to_numpy(),
        0
    )

    downside_deviation = (
        np.sqrt(np.mean(downside ** 2))
        * np.sqrt(252)
    )

    sortino = (
        excess_returns.mean() * 252
        / downside_deviation
        if downside_deviation > 0
        else np.nan
    )

    return {
        "Observations": n,
        "Total_Return": total_return,
        "CAGR": cagr,
        "Annualized_Volatility": annualized_volatility,
        "Sharpe_Ratio": sharpe,
        "Sortino_Ratio": sortino,
        "Maximum_Drawdown": drawdown.min()
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nCORRECTED WALK-FORWARD PORTFOLIO BACKTEST")
    print("=" * 70)

    config = load_config()

    returns = load_returns()

    risk_free_rate = config["risk"]["risk_free_rate"]

    initial_capital = config["portfolio"]["initial_capital"]

    print("\nInitial capital:", initial_capital)
    print("Lookback:", LOOKBACK, "trading days")
    print("Rebalancing: Monthly")
    print("Maximum allocation:", MAX_WEIGHT)
    print("Transaction cost:", TRANSACTION_COST * 100, "%")
    print("Daily portfolio weight drift: Enabled")

    daily_df, weights_df = run_backtest(
        returns,
        risk_free_rate
    )

    daily_wide = daily_df.pivot(
        index="Date",
        columns="Strategy",
        values="Net_Return"
    )

    daily_wide["SPY_Benchmark"] = returns.loc[
        daily_wide.index, "SPY"
    ]

    performance_records = []

    for strategy in daily_wide.columns:

        metrics = calculate_performance(
            daily_wide[strategy],
            risk_free_rate
        )

        metrics["Strategy"] = strategy

        performance_records.append(metrics)

    performance_df = pd.DataFrame(
        performance_records
    ).set_index("Strategy")

    wealth_df = (
        1 + daily_wide
    ).cumprod() * initial_capital

    daily_wide.to_csv(
        OUTPUT_DIR / "daily_backtest_returns.csv"
    )

    weights_df.to_csv(
        OUTPUT_DIR / "monthly_portfolio_weights.csv",
        index=False
    )

    performance_df.to_csv(
        OUTPUT_DIR / "backtest_performance.csv"
    )

    wealth_df.to_csv(
        OUTPUT_DIR / "portfolio_wealth.csv"
    )

    print("\nBACKTEST PERIOD:")
    print(daily_wide.index.min(), "to", daily_wide.index.max())

    print("\nOBSERVATIONS:", len(daily_wide))

    print("\nPERFORMANCE COMPARISON:")
    print(performance_df.round(4).to_string())

    print("\nFINAL PORTFOLIO VALUES:")
    print(wealth_df.iloc[-1].round(2).to_string())

    print("\nAVERAGE MONTHLY TURNOVER:")
    print(
        weights_df.groupby("Strategy")[
            "Turnover"
        ].mean().round(4).to_string()
    )

    print("\nOUTPUT FILES:")
    print("- daily_backtest_returns.csv")
    print("- monthly_portfolio_weights.csv")
    print("- backtest_performance.csv")
    print("- portfolio_wealth.csv")

    print("\nCORRECTED BACKTEST COMPLETED")


if __name__ == "__main__":
    main()
