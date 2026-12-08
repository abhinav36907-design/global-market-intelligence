
import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "features" / "market_regime_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "features" / "model_ready"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Selected using financial reasoning and correlation analysis.
SELECTED_FEATURES = [
    "spy_momentum_21d",
    "spy_momentum_63d",
    "spy_momentum_200d",
    "spy_volatility_21d",
    "spy_volatility_63d",
    "spy_drawdown_252d",
    "equity_breadth_21d",
    "equity_dispersion_21d",
    "gold_momentum_21d",
    "gold_relative_momentum_21d"
]


def load_features():
    features = pd.read_csv(
        INPUT_FILE,
        parse_dates=["Date"],
        index_col="Date"
    )

    missing_features = [
        feature for feature in SELECTED_FEATURES
        if feature not in features.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing selected features: {missing_features}"
        )

    selected = features[SELECTED_FEATURES].copy()

    if selected.isna().any().any():
        raise ValueError("Missing values found in selected features.")

    if not selected.index.is_monotonic_increasing:
        raise ValueError("Feature dates are not chronological.")

    if selected.index.has_duplicates:
        raise ValueError("Duplicate dates found.")

    return selected


def split_and_scale(features):
    split_index = int(len(features) * 0.80)

    train = features.iloc[:split_index].copy()
    test = features.iloc[split_index:].copy()

    scaler = StandardScaler()

    # Fit ONLY on training observations.
    train_scaled = scaler.fit_transform(train)

    # Use training parameters to transform test observations.
    test_scaled = scaler.transform(test)

    train_scaled = pd.DataFrame(
        train_scaled,
        index=train.index,
        columns=train.columns
    )

    test_scaled = pd.DataFrame(
        test_scaled,
        index=test.index,
        columns=test.columns
    )

    return train_scaled, test_scaled, scaler


def main():
    print("\nPREPARING MARKET REGIME MODEL DATA")
    print("=" * 65)

    features = load_features()

    print("Original observations:", len(features))
    print("Selected features:", len(SELECTED_FEATURES))

    train_scaled, test_scaled, scaler = split_and_scale(features)

    # Save datasets.
    train_scaled.to_csv(OUTPUT_DIR / "train_scaled.csv")
    test_scaled.to_csv(OUTPUT_DIR / "test_scaled.csv")

    # Save unscaled test data for interpretation.
    test_original = features.loc[test_scaled.index]
    test_original.to_csv(OUTPUT_DIR / "test_original.csv")

    # Save scaler for future use.
    joblib.dump(
        scaler,
        OUTPUT_DIR / "regime_scaler.pkl"
    )

    print("\nTRAINING DATA")
    print("Observations:", len(train_scaled))
    print("Start:", train_scaled.index.min())
    print("End:", train_scaled.index.max())

    print("\nTEST DATA")
    print("Observations:", len(test_scaled))
    print("Start:", test_scaled.index.min())
    print("End:", test_scaled.index.max())

    print("\nSCALED TRAINING FEATURE MEANS:")
    print(train_scaled.mean().round(4))

    print("\nSCALED TRAINING FEATURE STANDARD DEVIATIONS:")
    print(train_scaled.std(ddof=0).round(4))

    print("\nMISSING VALUES:")
    print("Train:", train_scaled.isna().sum().sum())
    print("Test:", test_scaled.isna().sum().sum())

    print("\nSAVED FILES:")
    print("- train_scaled.csv")
    print("- test_scaled.csv")
    print("- test_original.csv")
    print("- regime_scaler.pkl")

    print("\nMODELLING DATA PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
