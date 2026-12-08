
import pandas as pd
from pathlib import Path

BASE_PATH = Path("data/processed/regime")

FILES = [
    "all_market_regime_labels.csv",
    "final_regime_summary.csv",
    "regime_transition_matrix.csv",
    "final_model_centroids_scaled.csv"
]

for filename in FILES:

    file_path = BASE_PATH / filename

    print("\n" + "=" * 70)
    print(f"FILE: {filename}")
    print("=" * 70)

    df = pd.read_csv(file_path)

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head().to_string())

    print("\nData types:")
    print(df.dtypes)
