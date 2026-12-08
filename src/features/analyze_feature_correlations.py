
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "features" / "market_regime_features.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    features = pd.read_csv(
        INPUT_FILE,
        parse_dates=["Date"],
        index_col="Date"
    )

    correlation = features.corr()

    print("\nFEATURE CORRELATION ANALYSIS")
    print("=" * 65)

    print("\nCORRELATION MATRIX:")
    print(correlation.round(3).to_string())

    # Find highly correlated feature pairs.
    pairs = []

    columns = correlation.columns

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            value = correlation.iloc[i, j]

            if abs(value) >= 0.85:
                pairs.append({
                    "Feature_1": columns[i],
                    "Feature_2": columns[j],
                    "Correlation": round(value, 4)
                })

    print("\nHIGHLY CORRELATED FEATURE PAIRS")
    print("=" * 65)

    if pairs:
        high_corr = pd.DataFrame(pairs)
        print(high_corr.to_string(index=False))
        high_corr.to_csv(
            OUTPUT_DIR / "high_correlation_pairs.csv",
            index=False
        )
    else:
        print("No feature pairs exceeded 0.85 correlation.")

    # Save complete correlation matrix.
    correlation.to_csv(
        OUTPUT_DIR / "feature_correlation_matrix.csv"
    )

    # Create heatmap.
    plt.figure(figsize=(14, 11))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        center=0,
        fmt=".2f",
        square=True
    )

    plt.title("Market Regime Feature Correlation")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_correlation_heatmap.png",
        dpi=300
    )

    plt.close()

    print("\nSaved:")
    print("- feature_correlation_matrix.csv")
    print("- high_correlation_pairs.csv")
    print("- feature_correlation_heatmap.png")

    print("\nCORRELATION ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
