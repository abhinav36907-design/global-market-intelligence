
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "eda"
CONFIG_FILE = PROJECT_ROOT / "config" / "config.yaml"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_FILE, "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

TRADING_DAYS = config["risk"]["trading_days"]
RISK_FREE_RATE = config["risk"]["risk_free_rate"]


def load_returns():
    file_path = DATA_DIR / "daily_returns.csv"

    returns = pd.read_csv(
        file_path,
        parse_dates=["Date"],
        index_col="Date"
    )

    return returns.dropna()


def calculate_performance_metrics(returns):
    metrics = []

    for ticker in returns.columns:
        asset_returns = returns[ticker].dropna()

        total_return = (1 + asset_returns).prod() - 1

        annualized_return = (
            (1 + total_return) **
            (TRADING_DAYS / len(asset_returns))
        ) - 1

        annualized_volatility = (
            asset_returns.std() * np.sqrt(TRADING_DAYS)
        )

        annualized_mean_return = (
            asset_returns.mean() * TRADING_DAYS
        )

        sharpe_ratio = (
            (annualized_mean_return - RISK_FREE_RATE)
            / annualized_volatility
            if annualized_volatility > 0 else np.nan
        )

        # Include initial wealth of $1 in drawdown calculation.
        wealth = np.concatenate([
            [1.0],
            (1 + asset_returns).cumprod().to_numpy()
        ])

        running_max = np.maximum.accumulate(wealth)
        drawdown = (wealth / running_max) - 1
        max_drawdown = drawdown.min()

        metrics.append({
            "Ticker": ticker,
            "Total_Return_%": total_return * 100,
            "Annualized_Return_%": annualized_return * 100,
            "Annualized_Volatility_%": annualized_volatility * 100,
            "Sharpe_Ratio": sharpe_ratio,
            "Maximum_Drawdown_%": max_drawdown * 100
        })

    return pd.DataFrame(metrics).set_index("Ticker")


def plot_cumulative_growth(returns):
    wealth = (1 + returns).cumprod()

    plt.figure(figsize=(15, 8))

    for ticker in wealth.columns:
        plt.plot(wealth.index, wealth[ticker], label=ticker)

    plt.title("Cumulative Growth of $1 Across All Assets")
    plt.xlabel("Date")
    plt.ylabel("Growth of $1")
    plt.legend(loc="upper left", ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "cumulative_growth.png", dpi=300)
    plt.close()


def plot_correlation_matrix(returns):
    correlation = returns.corr()

    plt.figure(figsize=(13, 10))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        center=0,
        fmt=".2f"
    )

    plt.title("Asset Return Correlation Matrix")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "correlation_matrix.png", dpi=300)
    plt.close()

    return correlation


def main():
    print("\nSTARTING EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    returns = load_returns()

    metrics = calculate_performance_metrics(returns)
    metrics = metrics.sort_values(
        "Annualized_Return_%", ascending=False
    )

    correlation = plot_correlation_matrix(returns)
    plot_cumulative_growth(returns)

    metrics.to_csv(OUTPUT_DIR / "performance_metrics.csv")
    correlation.to_csv(OUTPUT_DIR / "correlation_matrix.csv")

    print("\nASSET PERFORMANCE METRICS")
    print(metrics.round(3).to_string())

    print("\nCORRELATION MATRIX")
    print(correlation.round(2).to_string())

    print("\nEDA COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
