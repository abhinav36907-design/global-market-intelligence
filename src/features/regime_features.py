
import pandas as pd
import numpy as np
import yaml

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_FILE = PROJECT_ROOT / "config" / "config.yaml"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "features"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_FILE, "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

BENCHMARK = config["market_regime"]["benchmark"]
LOOKBACKS = config["market_regime"]["lookback_periods"]
TRADING_DAYS = config["risk"]["trading_days"]


def load_market_data():
    prices = pd.read_csv(
        DATA_DIR / "global_market_prices.csv",
        parse_dates=["Date"],
        index_col="Date"
    )

    returns = pd.read_csv(
        DATA_DIR / "daily_returns.csv",
        parse_dates=["Date"],
        index_col="Date"
    )

    if BENCHMARK not in prices.columns:
        raise ValueError(f"Benchmark {BENCHMARK} not found.")

    return prices, returns


def get_equity_universe():
    assets = config["assets"]

    equity_tickers = (
        assets["us_stocks"]
        + assets["international_stocks"]
        + assets["equity_etfs"]
    )

    # Remove duplicates while preserving order.
    return list(dict.fromkeys(equity_tickers))


def create_market_features(prices, returns):
    features = pd.DataFrame(index=prices.index)

    benchmark_prices = prices[BENCHMARK]
    benchmark_returns = returns[BENCHMARK]

    # 1. Benchmark momentum
    for period in LOOKBACKS:
        features[f"spy_momentum_{period}d"] = (
            benchmark_prices.pct_change(period)
        )

    # 2. Benchmark realized volatility
    for period in [21, 63]:
        features[f"spy_volatility_{period}d"] = (
            benchmark_returns
            .rolling(window=period)
            .std()
            * np.sqrt(TRADING_DAYS)
        )

    # 3. Benchmark distance from its 200-day moving average
    moving_average_200 = benchmark_prices.rolling(
        window=200
    ).mean()

    features["spy_distance_from_200dma"] = (
        benchmark_prices / moving_average_200
    ) - 1

    # 4. Benchmark 252-day drawdown
    rolling_high = benchmark_prices.rolling(
        window=252,
        min_periods=1
    ).max()

    features["spy_drawdown_252d"] = (
        benchmark_prices / rolling_high
    ) - 1

    # 5. Equity market breadth and dispersion
    equity_tickers = get_equity_universe()

    missing_tickers = [
        ticker for ticker in equity_tickers
        if ticker not in prices.columns
    ]

    if missing_tickers:
        raise ValueError(
            f"Missing equity price columns: {missing_tickers}"
        )

    equity_momentum_21d = prices[equity_tickers].pct_change(21)

    features["equity_breadth_21d"] = (
        equity_momentum_21d.gt(0).mean(axis=1)
    )

    features["equity_median_momentum_21d"] = (
        equity_momentum_21d.median(axis=1)
    )

    features["equity_dispersion_21d"] = (
        equity_momentum_21d.std(axis=1)
    )

    # 6. Gold performance relative to equities
    gold_tickers = config["assets"]["gold_etfs"]

    gold_ticker = "GLD"

    if gold_ticker not in gold_tickers:
        raise ValueError("GLD is not configured in gold_etfs.")

    if gold_ticker not in prices.columns:
        raise ValueError("GLD price data not found.")

    gold_momentum_21d = prices[gold_ticker].pct_change(21)

    features["gold_momentum_21d"] = gold_momentum_21d

    features["gold_relative_momentum_21d"] = (
        gold_momentum_21d
        - benchmark_prices.pct_change(21)
    )

    # Replace infinite values and remove incomplete lookback rows.
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.dropna()

    return features


def main():
    print("\nSTARTING MARKET REGIME FEATURE ENGINEERING")
    print("=" * 65)

    prices, returns = load_market_data()

    print("Price data shape:", prices.shape)
    print("Return data shape:", returns.shape)

    features = create_market_features(prices, returns)

    output_file = OUTPUT_DIR / "market_regime_features.csv"
    features.to_csv(output_file, index_label="Date")

    print("\nFEATURE ENGINEERING SUMMARY")
    print("=" * 65)

    print("Total features:", len(features.columns))
    print("Total observations:", len(features))
    print("Start date:", features.index.min())
    print("End date:", features.index.max())

    print("\nFEATURE NAMES:")
    for feature in features.columns:
        print("-", feature)

    print("\nMISSING VALUES:")
    print(features.isna().sum())

    print("\nFEATURE STATISTICS:")
    print(features.describe().round(4).to_string())

    print("\nFIRST FIVE ROWS:")
    print(features.head().round(4).to_string())

    print("\nSaved to:", output_file)
    print("\nFEATURE ENGINEERING COMPLETED")


if __name__ == "__main__":
    main()
