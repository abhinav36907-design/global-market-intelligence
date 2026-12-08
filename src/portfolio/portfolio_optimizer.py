
import numpy as np
import pandas as pd
import yaml

from pathlib import Path
from scipy.optimize import minimize


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

PORTFOLIO_DIR = (
    PROJECT_ROOT / "data" / "processed" / "portfolio"
)

OUTPUT_DIR = PORTFOLIO_DIR / "optimization"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

def load_config():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# ============================================================
# LOAD RETURNS
# ============================================================

def load_returns():

    returns = pd.read_csv(
        PORTFOLIO_DIR / "portfolio_returns.csv",
        index_col=0,
        parse_dates=True
    )

    return returns.sort_index()


# ============================================================
# PORTFOLIO STATISTICS
# ============================================================

def portfolio_statistics(
    weights,
    mean_returns,
    covariance_matrix,
    risk_free_rate
):

    annual_return = np.dot(
        weights,
        mean_returns
    )

    annual_volatility = np.sqrt(
        np.dot(
            weights,
            np.dot(covariance_matrix, weights)
        )
    )

    sharpe_ratio = (
        (annual_return - risk_free_rate)
        / annual_volatility
        if annual_volatility > 0
        else 0
    )

    return (
        annual_return,
        annual_volatility,
        sharpe_ratio
    )


# ============================================================
# OBJECTIVE FUNCTIONS
# ============================================================

def minimum_variance_objective(
    weights,
    covariance_matrix
):

    return np.dot(
        weights,
        np.dot(covariance_matrix, weights)
    )


def negative_sharpe_objective(
    weights,
    mean_returns,
    covariance_matrix,
    risk_free_rate
):

    _, _, sharpe = portfolio_statistics(
        weights,
        mean_returns,
        covariance_matrix,
        risk_free_rate
    )

    return -sharpe


# ============================================================
# OPTIMIZATION
# ============================================================

def optimize_portfolios(
    mean_returns,
    covariance_matrix,
    max_weight,
    risk_free_rate
):

    number_of_assets = len(mean_returns)

    initial_weights = np.repeat(
        1 / number_of_assets,
        number_of_assets
    )

    bounds = tuple(
        (0, max_weight)
        for _ in range(number_of_assets)
    )

    constraints = [
        {
            "type": "eq",
            "fun": lambda weights: np.sum(weights) - 1
        }
    ]

    # Minimum variance
    minimum_variance_result = minimize(
        minimum_variance_objective,
        initial_weights,
        args=(covariance_matrix,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 2000, "ftol": 1e-12}
    )

    # Maximum Sharpe
    maximum_sharpe_result = minimize(
        negative_sharpe_objective,
        initial_weights,
        args=(
            mean_returns,
            covariance_matrix,
            risk_free_rate
        ),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 2000, "ftol": 1e-12}
    )

    if not minimum_variance_result.success:
        raise RuntimeError(
            "Minimum variance optimization failed: "
            + minimum_variance_result.message
        )

    if not maximum_sharpe_result.success:
        raise RuntimeError(
            "Maximum Sharpe optimization failed: "
            + maximum_sharpe_result.message
        )

    return {
        "Equal_Weight": initial_weights,
        "Minimum_Variance": minimum_variance_result.x,
        "Maximum_Sharpe": maximum_sharpe_result.x
    }


# ============================================================
# GENERATE PORTFOLIO REPORT
# ============================================================

def generate_portfolio_report(
    portfolio_weights,
    assets,
    mean_returns,
    covariance_matrix,
    risk_free_rate
):

    allocation_rows = []
    performance_rows = []

    for strategy, weights in portfolio_weights.items():

        annual_return, annual_volatility, sharpe = (
            portfolio_statistics(
                weights,
                mean_returns,
                covariance_matrix,
                risk_free_rate
            )
        )

        performance_rows.append({
            "Strategy": strategy,
            "Expected_Annual_Return": annual_return,
            "Expected_Annual_Volatility": annual_volatility,
            "Expected_Sharpe_Ratio": sharpe
        })

        for asset, weight in zip(assets, weights):

            allocation_rows.append({
                "Strategy": strategy,
                "Asset": asset,
                "Weight": weight
            })

    return (
        pd.DataFrame(allocation_rows),
        pd.DataFrame(performance_rows)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nPORTFOLIO OPTIMIZATION")
    print("=" * 65)

    config = load_config()

    returns = load_returns()

    # Historical estimates for this initial research run.
    # These are NOT the final backtest weights.
    mean_returns = (
        returns.mean() * 252
    ).to_numpy()

    covariance_matrix = (
        returns.cov() * 252
    ).to_numpy()

    assets = returns.columns.tolist()

    max_weight = 0.25

    risk_free_rate = config["risk"]["risk_free_rate"]

    initial_capital = config["portfolio"]["initial_capital"]

    print("\nAssets:", len(assets))
    print("Maximum allocation:", max_weight)
    print("Initial capital:", initial_capital)

    strategies = optimize_portfolios(
        mean_returns,
        covariance_matrix,
        max_weight,
        risk_free_rate
    )

    allocation_df, performance_df = (
        generate_portfolio_report(
            strategies,
            assets,
            mean_returns,
            covariance_matrix,
            risk_free_rate
        )
    )

    allocation_df["Investment_Amount"] = (
        allocation_df["Weight"] * initial_capital
    )

    # Validate weights.
    weight_checks = allocation_df.groupby(
        "Strategy"
    )["Weight"].sum()

    if not np.allclose(weight_checks.values, 1.0, atol=1e-6):
        raise ValueError("Portfolio weights do not sum to 100%.")

    if (allocation_df["Weight"] < -1e-8).any():
        raise ValueError("Negative portfolio weights detected.")

    if (allocation_df["Weight"] > max_weight + 1e-6).any():
        raise ValueError("Maximum asset allocation constraint violated.")

    allocation_df.to_csv(
        OUTPUT_DIR / "portfolio_allocations.csv",
        index=False
    )

    performance_df.to_csv(
        OUTPUT_DIR / "portfolio_performance.csv",
        index=False
    )

    print("\nPORTFOLIO PERFORMANCE:")
    print(performance_df.round(4).to_string(index=False))

    print("\nPORTFOLIO ALLOCATIONS:")
    print(
        allocation_df.pivot(
            index="Asset",
            columns="Strategy",
            values="Weight"
        ).round(4).to_string()
    )

    print("\nINVESTMENT AMOUNTS:")
    print(
        allocation_df.pivot(
            index="Asset",
            columns="Strategy",
            values="Investment_Amount"
        ).round(2).to_string()
    )

    print("\nOUTPUT FILES:")
    print("- portfolio_allocations.csv")
    print("- portfolio_performance.csv")

    print("\nPORTFOLIO OPTIMIZATION COMPLETED")


if __name__ == "__main__":
    main()
