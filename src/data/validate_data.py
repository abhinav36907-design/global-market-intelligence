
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
# 2. VALIDATION PARAMETERS
# ==================================================

OHLC_TOLERANCE = 1e-8

REQUIRED_COLUMNS = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]

PRICE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close"
]

NUMERIC_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]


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
# 4. VALIDATE INDIVIDUAL ASSET
# ==================================================

def validate_asset(ticker):

    file_path = RAW_DATA_PATH / f"{ticker}.csv"

    # Check file existence
    if not file_path.exists():

        return {
            "Ticker": ticker,
            "Status": "FILE NOT FOUND"
        }

    try:

        # Read CSV
        df = pd.read_csv(file_path)

        # Check required columns
        missing_columns = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing_columns:

            return {
                "Ticker": ticker,
                "Status": f"MISSING COLUMNS: {missing_columns}"
            }

        # ==========================================
        # 4.1 DATE VALIDATION
        # ==========================================

        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce"
        )

        invalid_dates = int(df["Date"].isna().sum())

        valid_dates = df["Date"].dropna()

        duplicate_dates = int(
            valid_dates.duplicated().sum()
        )

        chronological = bool(
            valid_dates.is_monotonic_increasing
        )

        # ==========================================
        # 4.2 NUMERIC VALIDATION
        # ==========================================

        for col in NUMERIC_COLUMNS:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

        # Missing values
        missing_values = int(
            df[REQUIRED_COLUMNS].isna().sum().sum()
        )

        # ==========================================
        # 4.3 INVALID PRICE VALIDATION
        # ==========================================

        invalid_prices = int(
            (df[PRICE_COLUMNS] <= 0)
            .any(axis=1)
            .sum()
        )

        # ==========================================
        # 4.4 OHLC VALIDATION
        # ==========================================

        max_ohlc = df[
            ["Open", "Low", "Close"]
        ].max(axis=1)

        min_ohlc = df[
            ["Open", "High", "Close"]
        ].min(axis=1)

        invalid_high = (
            df["High"] + OHLC_TOLERANCE
            < max_ohlc
        )

        invalid_low = (
            df["Low"] - OHLC_TOLERANCE
            > min_ohlc
        )

        invalid_ohlc = int(
            (invalid_high | invalid_low).sum()
        )

        # ==========================================
        # 4.5 VOLUME VALIDATION
        # ==========================================

        invalid_volume = int(
            (df["Volume"] < 0).sum()
        )

        # ==========================================
        # 4.6 FINAL VALIDATION
        # ==========================================

        passed = (
            missing_values == 0
            and invalid_dates == 0
            and duplicate_dates == 0
            and invalid_prices == 0
            and invalid_ohlc == 0
            and invalid_volume == 0
            and chronological
        )

        # ==========================================
        # 4.7 VALIDATION RESULT
        # ==========================================

        return {

            "Ticker": ticker,

            "Rows": len(df),

            "Start Date": (
                valid_dates.min().date()
                if not valid_dates.empty
                else None
            ),

            "End Date": (
                valid_dates.max().date()
                if not valid_dates.empty
                else None
            ),

            "Missing Values": missing_values,

            "Invalid Dates": invalid_dates,

            "Duplicate Dates": duplicate_dates,

            "Invalid Prices": invalid_prices,

            "Invalid OHLC": invalid_ohlc,

            "Invalid Volume": invalid_volume,

            "Chronological": chronological,

            "Status": (
                "PASS"
                if passed
                else "REVIEW REQUIRED"
            )
        }

    except Exception as error:

        return {
            "Ticker": ticker,
            "Status": f"ERROR: {error}"
        }


# ==================================================
# 5. RUN VALIDATION FOR ALL ASSETS
# ==================================================

def run_validation():

    tickers = get_all_tickers()

    results = []

    print("\nSTARTING FINANCIAL DATA VALIDATION")

    print("=" * 65)

    for ticker in tickers:

        print(f"Validating {ticker}...")

        result = validate_asset(ticker)

        results.append(result)

    # Convert results into DataFrame
    report = pd.DataFrame(results)

    # Save report
    report_path = (
        PROCESSED_DATA_PATH
        / "data_quality_report.csv"
    )

    report.to_csv(
        report_path,
        index=False
    )

    # ==========================================
    # 5.1 DISPLAY REPORT
    # ==========================================

    print("\n" + "=" * 65)

    print("FINANCIAL DATA QUALITY REPORT")

    print("=" * 65)

    print(report.to_string(index=False))

    # ==========================================
    # 5.2 VALIDATION SUMMARY
    # ==========================================

    print("\nVALIDATION SUMMARY")

    print("=" * 65)

    print(
        report["Status"]
        .value_counts()
        .to_string()
    )

    passed_count = (
        report["Status"] == "PASS"
    ).sum()

    failed_count = len(report) - passed_count

    print("\nTotal assets:", len(tickers))

    print("Passed:", passed_count)

    print("Requires review:", failed_count)

    print("\nReport saved at:")

    print(report_path)

    print("=" * 65)


# ==================================================
# 6. EXECUTION
# ==================================================

if __name__ == "__main__":

    run_validation()
