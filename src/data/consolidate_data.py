
import pandas as pd
import yaml

from pathlib import Path


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"

PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed"

PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)


with open(CONFIG_PATH, "r", encoding="utf-8") as file:

    config = yaml.safe_load(file)


# ==================================================
# 2. GET ALL ASSET TICKERS
# ==================================================

def get_all_tickers():

    assets = config["assets"]

    tickers = (
        assets["us_stocks"]
        + assets["international_stocks"]
        + assets["equity_etfs"]
        + assets["gold_etfs"]
    )

    return list(dict.fromkeys(tickers))


# ==================================================
# 3. LOAD INDIVIDUAL ASSET DATA
# ==================================================

def load_asset_data(ticker):

    file_path = RAW_DATA_PATH / f"{ticker}.csv"

    if not file_path.exists():

        raise FileNotFoundError(
            f"Dataset not found for {ticker}"
        )

    df = pd.read_csv(
        file_path,
        parse_dates=["Date"]
    )

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values("Date")

    df = df.drop_duplicates(
        subset="Date",
        keep="last"
    )

    # Use adjusted Close as the price series
    price = df.set_index("Date")["Close"]

    price.name = ticker

    return price


# ==================================================
# 4. CONSOLIDATE ALL ASSETS
# ==================================================

def consolidate_market_data():

    tickers = get_all_tickers()

    asset_data = []

    print("\nSTARTING DATA CONSOLIDATION")

    print("=" * 55)

    for ticker in tickers:

        print(f"Loading {ticker}...")

        price = load_asset_data(ticker)

        asset_data.append(price)

    # Combine all assets using their dates
    consolidated = pd.concat(
        asset_data,
        axis=1,
        join="outer"
    )

    consolidated = consolidated.sort_index()

    # Save consolidated dataset
    output_file = (
        PROCESSED_DATA_PATH
        / "global_market_prices.csv"
    )

    consolidated.to_csv(
        output_file,
        index_label="Date"
    )

    # ==================================================
    # 5. DATASET SUMMARY
    # ==================================================

    print("\n" + "=" * 55)

    print("GLOBAL MARKET DATASET SUMMARY")

    print("=" * 55)

    print("Total assets:", len(consolidated.columns))

    print("Total observations:", len(consolidated))

    print("Start date:", consolidated.index.min())

    print("End date:", consolidated.index.max())

    print("\nDataset shape:", consolidated.shape)

    print("\nMissing values by asset:")

    print(consolidated.isna().sum())

    print("\nFirst five observations:")

    print(consolidated.head())

    print("\nDataset saved at:")

    print(output_file)


# ==================================================
# 6. EXECUTION
# ==================================================

if __name__ == "__main__":

    consolidate_market_data()
