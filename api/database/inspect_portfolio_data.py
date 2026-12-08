
import pandas as pd
from pathlib import Path

BASE_PATH = Path("data/processed/portfolio")

FILES = [
    "backtest_performance.csv",
    "portfolio_wealth.csv",
    "daily_backtest_returns.csv",
    "monthly_portfolio_weights.csv",
    "portfolio_performance.csv",
    "portfolio_allocations.csv"
]

for filename in FILES:

    matches = list(BASE_PATH.rglob(filename))

    print("\n" + "=" * 80)
    print(f"FILE: {filename}")
    print("=" * 80)

    if not matches:
        print("FILE NOT FOUND")
        continue

    for file_path in matches:

        print(f"\nLOCATION: {file_path.resolve()}")

        df = pd.read_csv(file_path)

        print("\nShape:", df.shape)
        print("\nColumns:", df.columns.tolist())
        print("\nFirst 3 rows:")
        print(df.head(3).to_string(index=False))
        print("\nData types:")
        print(df.dtypes)
