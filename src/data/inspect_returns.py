
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

PRICE_FILE = DATA_DIR / "global_market_prices.csv"
RETURN_FILE = DATA_DIR / "daily_returns.csv"


def main():
    prices = pd.read_csv(
        PRICE_FILE, parse_dates=["Date"], index_col="Date"
    )

    returns = pd.read_csv(
        RETURN_FILE, parse_dates=["Date"], index_col="Date"
    )

    threshold = 0.15

    flagged_mask = returns.abs() > threshold
    flagged_positions = flagged_mask.stack()
    flagged_positions = flagged_positions[flagged_positions]

    print("\nRETURN OUTLIER INSPECTION")
    print("=" * 70)
    print(f"Threshold: {threshold:.0%}")
    print("Flagged observations:", len(flagged_positions))

    records = []

    for date, ticker in flagged_positions.index:
        position = prices.index.get_loc(date)

        previous_price = prices.iloc[position - 1][ticker]
        current_price = prices.loc[date, ticker]
        signed_return = returns.loc[date, ticker]

        records.append({
            "Date": date.date(),
            "Ticker": ticker,
            "Daily_Return_%": round(signed_return * 100, 2),
            "Previous_Price": round(previous_price, 4),
            "Current_Price": round(current_price, 4)
        })

    if records:
        report = pd.DataFrame(records)
        report["Absolute_Return_%"] = report["Daily_Return_%"].abs()
        report = report.sort_values(
            "Absolute_Return_%", ascending=False
        )

        print("\nFLAGGED MOVEMENTS:")
        print(report.to_string(index=False))

        report.to_csv(
            DATA_DIR / "return_outlier_report.csv",
            index=False
        )

    # Correct calculation: one maximum absolute return per asset.
    print("\nLARGEST ABSOLUTE DAILY RETURN BY ASSET")
    print("=" * 70)

    max_records = []

    for ticker in returns.columns:
        date = returns[ticker].abs().idxmax()
        daily_return = returns.loc[date, ticker]

        position = prices.index.get_loc(date)

        max_records.append({
            "Ticker": ticker,
            "Date": date.date(),
            "Daily_Return_%": round(daily_return * 100, 2),
            "Previous_Price": round(
                prices.iloc[position - 1][ticker], 4
            ),
            "Current_Price": round(
                prices.loc[date, ticker], 4
            )
        })

    max_report = pd.DataFrame(max_records)
    print(max_report.to_string(index=False))

    max_report.to_csv(
        DATA_DIR / "maximum_daily_returns.csv",
        index=False
    )

    print("\nReports saved successfully.")
    print("Inspection completed.")


if __name__ == "__main__":
    main()
