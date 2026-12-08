
import pandas as pd
from pathlib import Path

BASE_PATH = Path("data/processed/risk")

FILES = [
    "historical_var_cvar.csv",
    "parametric_var.csv",
    "historical_stress_tests.csv",
    "component_risk_contribution.csv",
    "portfolio_concentration.csv",
    "var_backtest_summary.csv"
]

for filename in FILES:

    matches = list(BASE_PATH.rglob(filename))

    print("\n" + "=" * 75)
    print(f"FILE: {filename}")
    print("=" * 75)

    if not matches:
        print("FILE NOT FOUND")
        continue

    for file_path in matches:

        df = pd.read_csv(file_path)

        print("\nLocation:", file_path)
        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())
        print("\nFirst 3 rows:")
        print(df.head(3).to_string(index=False))
