
from pathlib import Path
import pandas as pd

INPUT_FILE = Path(
    "data/processed/risk/var_backtest/var_exceptions.csv"
)

df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])

print("=" * 75)
print("VAR EXCEPTION DATE COMPARISON")
print("=" * 75)

for confidence in [0.95, 0.99]:

    subset = df[df["Confidence_Level"] == confidence]

    print(f"\nCONFIDENCE LEVEL: {confidence:.0%}")
    print("-" * 75)

    exception_dates = {}

    for strategy in subset["Strategy"].unique():

        dates = set(
            subset.loc[
                subset["Strategy"] == strategy, "Date"
            ].dt.normalize()
        )

        exception_dates[strategy] = dates

        print(f"\n{strategy}: {len(dates)} exceptions")

    strategies = list(exception_dates.keys())

    print("\nPAIRWISE DATE OVERLAP:")

    for i in range(len(strategies)):
        for j in range(i + 1, len(strategies)):

            a = exception_dates[strategies[i]]
            b = exception_dates[strategies[j]]

            overlap = len(a.intersection(b))
            union = len(a.union(b))

            jaccard = overlap / union if union else 0

            print(
                f"{strategies[i]} vs {strategies[j]}: "
                f"overlap={overlap}, "
                f"Jaccard={jaccard:.4f}"
            )

    print("\nEXCEPTIONS SHARED BY ALL STRATEGIES:")

    common_dates = set.intersection(
        *exception_dates.values()
    )

    print(f"Count: {len(common_dates)}")

    for date in sorted(common_dates):
        print(date.date())

print("\nCOMPARISON COMPLETED")
