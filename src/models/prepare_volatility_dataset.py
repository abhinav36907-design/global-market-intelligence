
import numpy as np
import pandas as pd

from pathlib import Path


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "volatility"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FORECAST_HORIZON = 21
ANNUALIZATION_FACTOR = 252

# Same chronological cutoff used in regime modelling
TRAIN_TEST_CUTOFF = "2025-01-31"

ASSETS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "ASML", "TSM", "BABA",
    "SPY", "QQQ", "EFA", "EEM",
    "GLD", "IAU"
]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    returns = pd.read_csv(
        DATA_DIR / "daily_returns.csv",
        parse_dates=["Date"],
        index_col="Date"
    )

    prices = pd.read_csv(
        DATA_DIR / "global_market_prices.csv",
        parse_dates=["Date"],
        index_col="Date"
    )

    returns = returns[ASSETS]
    prices = prices[ASSETS]

    returns = returns.sort_index()
    prices = prices.sort_index()

    return returns, prices


# ============================================================
# CREATE FEATURES FOR ONE ASSET
# ============================================================

def create_asset_features(asset, returns, prices):

    asset_returns = returns[asset]
    asset_prices = prices[asset]

    features = pd.DataFrame(index=returns.index)

    # Historical returns
    features["return_1d"] = asset_returns
    features["return_5d"] = asset_prices.pct_change(5)
    features["return_21d"] = asset_prices.pct_change(21)
    features["return_63d"] = asset_prices.pct_change(63)

    # Historical annualized volatility
    features["volatility_5d"] = (
        asset_returns.rolling(5).std()
        * np.sqrt(ANNUALIZATION_FACTOR)
    )

    features["volatility_21d"] = (
        asset_returns.rolling(21).std()
        * np.sqrt(ANNUALIZATION_FACTOR)
    )

    features["volatility_63d"] = (
        asset_returns.rolling(63).std()
        * np.sqrt(ANNUALIZATION_FACTOR)
    )

    # Downside volatility
    negative_returns = asset_returns.clip(upper=0)

    features["downside_volatility_21d"] = (
        negative_returns.rolling(21).std()
        * np.sqrt(ANNUALIZATION_FACTOR)
    )

    # Distance from recent high
    rolling_high = asset_prices.rolling(63).max()

    features["drawdown_63d"] = (
        asset_prices / rolling_high - 1
    )

    # Market-wide context using SPY
    spy_returns = returns["SPY"]
    spy_prices = prices["SPY"]

    features["spy_volatility_21d"] = (
        spy_returns.rolling(21).std()
        * np.sqrt(ANNUALIZATION_FACTOR)
    )

    features["spy_volatility_63d"] = (
        spy_returns.rolling(63).std()
        * np.sqrt(ANNUALIZATION_FACTOR)
    )

    features["spy_momentum_21d"] = (
        spy_prices.pct_change(21)
    )

    features["spy_momentum_63d"] = (
        spy_prices.pct_change(63)
    )

    # Current 21-day volatility is our baseline forecast
    features["baseline_volatility"] = (
        features["volatility_21d"]
    )

    # --------------------------------------------------------
    # TARGET: NEXT 21 TRADING DAYS' REALIZED VOLATILITY
    # --------------------------------------------------------

    # At date t, this uses returns from t+1 through t+21.
    # Therefore, it does not use future returns as features.

    features["target_volatility"] = (
        asset_returns
        .rolling(FORECAST_HORIZON)
        .std()
        .shift(-FORECAST_HORIZON)
        * np.sqrt(ANNUALIZATION_FACTOR)
    )

    # Date on which the target window finishes
    features["target_end_date"] = pd.Series(
        features.index,
        index=features.index
    ).shift(-FORECAST_HORIZON)

    features["Asset"] = asset

    return features


# ============================================================
# BUILD COMPLETE MULTI-ASSET DATASET
# ============================================================

def build_dataset(returns, prices):

    all_asset_data = []

    for asset in ASSETS:

        print(f"Preparing features for {asset}...")

        asset_data = create_asset_features(
            asset,
            returns,
            prices
        )

        all_asset_data.append(asset_data)

    dataset = pd.concat(
        all_asset_data,
        axis=0
    )

    dataset = dataset.reset_index(
        names="Date"
    )

    dataset = dataset.sort_values(
        ["Date", "Asset"]
    ).reset_index(drop=True)

    return dataset


# ============================================================
# CLEAN DATASET
# ============================================================

def clean_dataset(dataset):

    dataset = dataset.replace(
        [np.inf, -np.inf],
        np.nan
    )

    feature_columns = [
        column
        for column in dataset.columns
        if column not in [
            "Date",
            "Asset",
            "target_volatility",
            "target_end_date"
        ]
    ]

    dataset = dataset.dropna(
        subset=feature_columns + [
            "target_volatility",
            "target_end_date"
        ]
    )

    dataset = dataset[
        dataset["target_volatility"] >= 0
    ]

    return dataset


# ============================================================
# TIME-BASED TRAIN AND TEST SPLIT
# ============================================================

def split_dataset(dataset):

    cutoff = pd.Timestamp(
        TRAIN_TEST_CUTOFF
    )

    # Training target windows must finish on or before cutoff.
    # This creates a 21-observation purge gap.

    train = dataset[
        dataset["target_end_date"] <= cutoff
    ].copy()

    # Test forecasts start after the training cutoff.
    # Their future target windows must also be observable.

    test = dataset[
        (dataset["Date"] > cutoff)
        & (dataset["target_end_date"] > cutoff)
    ].copy()

    return train, test


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nVOLATILITY FORECASTING DATASET")
    print("=" * 65)

    returns, prices = load_data()

    print("\nLoaded price and return data.")
    print("Number of assets:", len(ASSETS))
    print("Return data shape:", returns.shape)
    print("Price data shape:", prices.shape)

    dataset = build_dataset(
        returns,
        prices
    )

    dataset = clean_dataset(dataset)

    train, test = split_dataset(dataset)

    # Save complete dataset
    dataset.to_csv(
        OUTPUT_DIR / "volatility_dataset.csv",
        index=False
    )

    # Save chronological splits
    train.to_csv(
        OUTPUT_DIR / "volatility_train.csv",
        index=False
    )

    test.to_csv(
        OUTPUT_DIR / "volatility_test.csv",
        index=False
    )

    # --------------------------------------------------------
    # DISPLAY VALIDATION INFORMATION
    # --------------------------------------------------------

    print("\nCOMPLETE DATASET:")
    print("Shape:", dataset.shape)

    print("\nTRAINING DATA:")
    print("Shape:", train.shape)
    print("Feature dates:", train["Date"].min(), "to", train["Date"].max())
    print("Latest training target end:", train["target_end_date"].max())

    print("\nTEST DATA:")
    print("Shape:", test.shape)
    print("Feature dates:", test["Date"].min(), "to", test["Date"].max())
    print("Latest test target end:", test["target_end_date"].max())

    print("\nASSET COUNTS IN TRAINING DATA:")
    print(train["Asset"].value_counts().sort_index().to_string())

    print("\nASSET COUNTS IN TEST DATA:")
    print(test["Asset"].value_counts().sort_index().to_string())

    print("\nTARGET VOLATILITY STATISTICS:")
    print(
        dataset["target_volatility"]
        .describe()
        .round(4)
        .to_string()
    )

    print("\nMISSING VALUES:")
    print(dataset.isnull().sum().sum())

    print("\nOUTPUT FILES:")
    print("- volatility_dataset.csv")
    print("- volatility_train.csv")
    print("- volatility_test.csv")

    print("\nVOLATILITY DATASET PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
