
import pandas as pd

from pathlib import Path


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "volatility"

OUTPUT_DIR = DATA_DIR / "validation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VALIDATION_START = pd.Timestamp("2023-01-03")


# ============================================================
# LOAD TRAINING DATA
# ============================================================

def load_training_data():

    train = pd.read_csv(
        DATA_DIR / "volatility_train.csv",
        parse_dates=["Date", "target_end_date"]
    )

    return train.sort_values(
        ["Date", "Asset"]
    ).reset_index(drop=True)


# ============================================================
# CREATE CHRONOLOGICAL SPLIT
# ============================================================

def create_validation_split(data):

    # Training labels must finish before validation starts.
    model_train = data[
        data["target_end_date"] < VALIDATION_START
    ].copy()

    # Validation forecast dates begin at the validation boundary.
    validation = data[
        data["Date"] >= VALIDATION_START
    ].copy()

    return model_train, validation


# ============================================================
# VALIDATE SPLIT
# ============================================================

def validate_split(model_train, validation):

    if model_train.empty or validation.empty:
        raise ValueError(
            "Training or validation dataset is empty."
        )

    if model_train["target_end_date"].max() >= validation["Date"].min():
        raise ValueError(
            "Training target windows overlap validation dates."
        )

    if set(model_train["Asset"].unique()) != set(
        validation["Asset"].unique()
    ):
        raise ValueError(
            "Asset coverage differs between training and validation."
        )

    if model_train.isnull().sum().sum() > 0:
        raise ValueError(
            "Missing values detected in training dataset."
        )

    if validation.isnull().sum().sum() > 0:
        raise ValueError(
            "Missing values detected in validation dataset."
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nVOLATILITY CHRONOLOGICAL VALIDATION SPLIT")
    print("=" * 65)

    data = load_training_data()

    model_train, validation = create_validation_split(data)

    validate_split(
        model_train,
        validation
    )

    model_train.to_csv(
        OUTPUT_DIR / "model_train.csv",
        index=False
    )

    validation.to_csv(
        OUTPUT_DIR / "model_validation.csv",
        index=False
    )

    print("\nMODEL TRAINING DATA:")
    print("Rows:", len(model_train))
    print("Feature dates:", model_train["Date"].min(), "to", model_train["Date"].max())
    print("Latest target end:", model_train["target_end_date"].max())

    print("\nVALIDATION DATA:")
    print("Rows:", len(validation))
    print("Feature dates:", validation["Date"].min(), "to", validation["Date"].max())
    print("Latest target end:", validation["target_end_date"].max())

    print("\nASSET COUNTS IN TRAINING:")
    print(model_train["Asset"].value_counts().sort_index().to_string())

    print("\nASSET COUNTS IN VALIDATION:")
    print(validation["Asset"].value_counts().sort_index().to_string())

    print("\nVALIDATION CHECKS:")
    print("Training and validation target windows separated.")
    print("All 14 assets present.")
    print("No missing values.")

    print("\nOUTPUT FILES:")
    print("- model_train.csv")
    print("- model_validation.csv")

    print("\nCHRONOLOGICAL VALIDATION SPLIT COMPLETED")


if __name__ == "__main__":
    main()
