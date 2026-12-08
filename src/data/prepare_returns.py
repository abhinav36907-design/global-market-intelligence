
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "global_market_prices.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_prices():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Consolidated price dataset not found: {INPUT_FILE}"
        )

    prices = pd.read_csv(
        INPUT_FILE,
        parse_dates=["Date"],
        index_col="Date"
    )

    prices = prices.sort_index()

    if prices.index.has_duplicates:
        raise ValueError("Duplicate dates found in price dataset.")

    if not prices.index.is_monotonic_increasing:
        raise ValueError("Dates are not in chronological order.")

    if prices.isna().any().any():
        raise ValueError(
            "Missing prices detected. Resolve them before calculating returns."
        )

    if (prices <= 0).any().any():
        raise ValueError("Zero or negative prices detected.")

    return prices


def calculate_returns(prices):
    # Daily simple percentage returns
    daily_returns = prices.pct_change(fill_method=None)

    # Daily logarithmic returns
    log_returns = np.log(prices / prices.shift(1))

    # Annualized rolling volatility
    volatility_21d = (
        daily_returns.rolling(window=21).std() * np.sqrt(252)
    )

    volatility_63d = (
        daily_returns.rolling(window=63).std() * np.sqrt(252)
    )

    return daily_returns, log_returns, volatility_21d, volatility_63d


def save_datasets(daily_returns, log_returns, volatility_21d, volatility_63d):
    daily_returns.to_csv(OUTPUT_DIR / "daily_returns.csv")
    log_returns.to_csv(OUTPUT_DIR / "log_returns.csv")
    volatility_21d.to_csv(OUTPUT_DIR / "volatility_21d.csv")
    volatility_63d.to_csv(OUTPUT_DIR / "volatility_63d.csv")


def main():
    print("\nSTARTING RETURNS AND VOLATILITY PIPELINE")
    print("=" * 60)

    prices = load_prices()

    print("Price dataset loaded:", prices.shape)

    daily_returns, log_returns, volatility_21d, volatility_63d = (
        calculate_returns(prices)
    )

    save_datasets(
        daily_returns,
        log_returns,
        volatility_21d,
        volatility_63d
    )

    print("\nDATASET SUMMARY")
    print("=" * 60)
    print("Assets:", len(prices.columns))
    print("Price observations:", len(prices))
    print("Daily return observations:", daily_returns.dropna().shape[0])

    print("\nDaily return statistics:")
    print(daily_returns.describe().round(4))

    print("\n21-day annualized volatility:")
    print(volatility_21d.tail(1).round(4))

    print("\n63-day annualized volatility:")
    print(volatility_63d.tail(1).round(4))

    print("\nFIRST FIVE DAILY RETURNS:")
    print(daily_returns.head().round(5))

    print("\nSaved files:")
    print("- daily_returns.csv")
    print("- log_returns.csv")
    print("- volatility_21d.csv")
    print("- volatility_63d.csv")

    print("\nPIPELINE COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
