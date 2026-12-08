
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_FILE = Path(
    "data/processed/portfolio/backtest/daily_backtest_returns.csv"
)

df = pd.read_csv(INPUT_FILE, index_col=0, parse_dates=True)

print("=" * 75)
print("DAILY PORTFOLIO RETURN DIAGNOSTICS")
print("=" * 75)

print("\nDATA SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nFIRST FIVE ROWS:")
print(df.head().to_string())

print("\nSUMMARY STATISTICS:")
print(df.describe().round(6).to_string())

print("\nCORRELATION MATRIX:")
print(df.corr().round(4).to_string())

print("\nPAIRWISE DIFFERENCE CHECK:")

columns = df.columns.tolist()

for i in range(len(columns)):
    for j in range(i + 1, len(columns)):
        a = df[columns[i]]
        b = df[columns[j]]

        max_difference = (a - b).abs().max()
        identical = np.allclose(a, b, equal_nan=True)

        print(
            f"{columns[i]} vs {columns[j]}: "
            f"identical={identical}, "
            f"max_abs_difference={max_difference:.10f}"
        )

print("\nDIAGNOSTICS COMPLETED")
