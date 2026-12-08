
import time
import yaml
import yfinance as yf
import pandas as pd

from pathlib import Path


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)


# ==================================================
# 2. DATA STORAGE PATHS
# ==================================================

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"

RAW_DATA_PATH.mkdir(parents=True, exist_ok=True)


# ==================================================
# 3. GET ALL ASSET TICKERS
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
# 4. DOWNLOAD ONE ASSET WITH RETRIES
# ==================================================

def download_single_asset(ticker, period, interval):

    max_attempts = 3

    for attempt in range(1, max_attempts + 1):

        print(f"\nAttempt {attempt}/{max_attempts} for {ticker}")

        try:

            data = yf.download(
                ticker,
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=30
            )

            if data is None or data.empty:

                print(f"No data returned for {ticker}")

            else:

                # Handle MultiIndex columns
                if isinstance(data.columns, pd.MultiIndex):

                    data.columns = data.columns.get_level_values(0)

                # Remove duplicate columns if any
                data = data.loc[:, ~data.columns.duplicated()]

                # Standardize date index
                data.index = pd.to_datetime(data.index)

                if data.index.tz is not None:
                    data.index = data.index.tz_localize(None)

                data = data.sort_index()

                # Remove duplicate dates
                data = data[~data.index.duplicated(keep="last")]

                # Validate required columns
                required_columns = [
                    "Open",
                    "High",
                    "Low",
                    "Close",
                    "Volume"
                ]

                missing_columns = [
                    col for col in required_columns
                    if col not in data.columns
                ]

                if missing_columns:

                    raise ValueError(
                        f"Missing columns: {missing_columns}"
                    )

                # Save CSV
                output_file = RAW_DATA_PATH / f"{ticker}.csv"

                data.to_csv(output_file, index_label="Date")

                print(f"SUCCESS: {ticker} saved")

                return True

        except Exception as error:

            print(f"ERROR downloading {ticker}: {error}")

        if attempt < max_attempts:

            wait_time = attempt * 5

            print(
                f"Retrying {ticker} after {wait_time} seconds..."
            )

            time.sleep(wait_time)

    print(f"FAILED: Unable to download {ticker}")

    return False


# ==================================================
# 5. MAIN DATA COLLECTION PIPELINE
# ==================================================

def download_market_data():

    tickers = get_all_tickers()

    period = config["data"]["period"]

    interval = config["data"]["interval"]

    successful_downloads = []

    failed_downloads = []

    print("\n" + "=" * 55)

    print("GLOBAL FINANCIAL MARKET DATA COLLECTION")

    print("=" * 55)

    print(f"Total assets: {len(tickers)}")

    print(f"Historical period: {period}")

    print(f"Interval: {interval}")

    print("=" * 55)

    for ticker in tickers:

        print(f"\nDownloading {ticker}...")

        success = download_single_asset(
            ticker,
            period,
            interval
        )

        if success:

            successful_downloads.append(ticker)

        else:

            failed_downloads.append(ticker)

    # ==================================================
    # 6. SAVE FAILED ASSETS REPORT
    # ==================================================

    failed_report = pd.DataFrame({
        "Failed_Ticker": failed_downloads
    })

    failed_report.to_csv(
        RAW_DATA_PATH / "failed_downloads.csv",
        index=False
    )

    # ==================================================
    # 7. FINAL SUMMARY
    # ==================================================

    print("\n" + "=" * 55)

    print("DATA COLLECTION SUMMARY")

    print("=" * 55)

    print(
        f"Successful downloads: "
        f"{len(successful_downloads)}/{len(tickers)}"
    )

    print(
        f"Failed downloads: "
        f"{len(failed_downloads)}/{len(tickers)}"
    )

    print("\nSuccessful assets:")

    print(successful_downloads)

    print("\nFailed assets:")

    print(failed_downloads)

    print("\nData storage location:")

    print(RAW_DATA_PATH)

    print("\n" + "=" * 55)

    if not failed_downloads:

        print("ALL ASSETS DOWNLOADED SUCCESSFULLY!")

    else:

        print("SOME ASSETS COULD NOT BE DOWNLOADED.")

    print("=" * 55)


# ==================================================
# 8. EXECUTION
# ==================================================

if __name__ == "__main__":

    download_market_data()
