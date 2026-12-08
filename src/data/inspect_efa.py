
import pandas as pd
from pathlib import Path

pd.set_option("display.precision", 15)
pd.set_option("display.max_columns", None)

file_path = Path("data/raw/EFA.csv")

df = pd.read_csv(file_path, parse_dates=["Date"])

# Convert prices to numeric
price_columns = ["Open", "High", "Low", "Close"]

for col in price_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Calculate OHLC validation conditions
df["High_Below_Max"] = (
    df["High"] <
    df[["Open", "Low", "Close"]].max(axis=1)
)

df["Low_Above_Min"] = (
    df["Low"] >
    df[["Open", "High", "Close"]].min(axis=1)
)

# Calculate numerical differences
df["High_Difference"] = (
    df["High"] -
    df[["Open", "Low", "Close"]].max(axis=1)
)

df["Low_Difference"] = (
    df["Low"] -
    df[["Open", "High", "Close"]].min(axis=1)
)

# Extract suspicious rows
problem_rows = df[
    df["High_Below_Max"] | df["Low_Above_Min"]
]

print("\nEFA PRECISION INVESTIGATION")
print("=" * 80)

print(problem_rows.to_string(index=False))

print("\nNumber of suspicious observations:", len(problem_rows))

print("\nExact validation conditions:")
print(problem_rows[
    ["Date", "High_Below_Max", "Low_Above_Min",
     "High_Difference", "Low_Difference"]
].to_string(index=False))
