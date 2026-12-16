
import json
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "volatility"

MODEL_DIR = PROJECT_ROOT / "data" / "models" / "volatility"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "volatility"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ============================================================
# FEATURE CONFIGURATION
# ============================================================

NUMERIC_FEATURES = [
    "return_1d",
    "return_5d",
    "return_21d",
    "return_63d",
    "volatility_5d",
    "volatility_21d",
    "volatility_63d",
    "downside_volatility_21d",
    "drawdown_63d",
    "spy_volatility_21d",
    "spy_volatility_63d",
    "spy_momentum_21d",
    "spy_momentum_63d"
]
TARGET = "target_volatility"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    train = pd.read_csv(
        DATA_DIR / "volatility_train.csv",
        parse_dates=["Date", "target_end_date"]
    )

    test = pd.read_csv(
        DATA_DIR / "volatility_test.csv",
        parse_dates=["Date", "target_end_date"]
    )

    return train, test


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(train, test):

    X_train_numeric = train[NUMERIC_FEATURES].copy()
    X_test_numeric = test[NUMERIC_FEATURES].copy()

    # One-hot encode asset names
    train_assets = pd.get_dummies(
        train["Asset"],
        prefix="Asset",
        dtype=float
    )

    test_assets = pd.get_dummies(
        test["Asset"],
        prefix="Asset",
        dtype=float
    )

    # Ensure identical asset columns in train and test
    test_assets = test_assets.reindex(
        columns=train_assets.columns,
        fill_value=0
    )

    X_train = pd.concat(
        [X_train_numeric, train_assets],
        axis=1
    )

    X_test = pd.concat(
        [X_test_numeric, test_assets],
        axis=1
    )

    y_train = train[TARGET]
    y_test = test[TARGET]

    return X_train, X_test, y_train, y_test


# ============================================================
# TRAIN XGBOOST MODEL
# ============================================================

def train_model(X_train, y_train):

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist"
    )

    model.fit(
        X_train,
        y_train,
        verbose=False
    )

    return model


# ============================================================
# EVALUATION METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mape = mean_absolute_percentage_error(
        actual,
        predicted
    ) * 100

    r2 = r2_score(
        actual,
        predicted
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_Percent": mape,
        "R2": r2
    }


# ============================================================
# COMPARE MODEL AGAINST BASELINE
# ============================================================

def evaluate_model(test, predictions):

    results = test[
        ["Date", "target_end_date", "Asset"]
    ].copy()

    results["Actual_Volatility"] = test[
        TARGET
    ].values

    results["XGBoost_Prediction"] = predictions

    results["Baseline_Prediction"] = test[
        "baseline_volatility"
    ].values

    # Prevent negative volatility predictions
    results["XGBoost_Prediction"] = (
        results["XGBoost_Prediction"].clip(lower=0)
    )

    actual = results["Actual_Volatility"]

    xgb_predictions = results[
        "XGBoost_Prediction"
    ]

    baseline_predictions = results[
        "Baseline_Prediction"
    ]

    xgb_metrics = calculate_metrics(
        actual,
        xgb_predictions
    )

    baseline_metrics = calculate_metrics(
        actual,
        baseline_predictions
    )

    comparison = pd.DataFrame(
        {
            "XGBoost": xgb_metrics,
            "Rolling_21d_Baseline": baseline_metrics
        }
    ).T

    comparison["MAE_Improvement_Percent"] = (
        (
            baseline_metrics["MAE"] -
            xgb_metrics["MAE"]
        )
        / baseline_metrics["MAE"]
    ) * 100

    comparison["RMSE_Improvement_Percent"] = (
        (
            baseline_metrics["RMSE"] -
            xgb_metrics["RMSE"]
        )
        / baseline_metrics["RMSE"]
    ) * 100

    return results, comparison


# ============================================================
# PER-ASSET EVALUATION
# ============================================================

def evaluate_per_asset(results):

    asset_results = []

    for asset, group in results.groupby("Asset"):

        actual = group["Actual_Volatility"]

        xgb_predictions = group[
            "XGBoost_Prediction"
        ]

        baseline_predictions = group[
            "Baseline_Prediction"
        ]

        xgb_metrics = calculate_metrics(
            actual,
            xgb_predictions
        )

        baseline_metrics = calculate_metrics(
            actual,
            baseline_predictions
        )

        asset_results.append(
            {
                "Asset": asset,

                "XGBoost_MAE": xgb_metrics["MAE"],
                "Baseline_MAE": baseline_metrics["MAE"],

                "XGBoost_RMSE": xgb_metrics["RMSE"],
                "Baseline_RMSE": baseline_metrics["RMSE"],

                "XGBoost_MAPE": xgb_metrics["MAPE_Percent"],
                "Baseline_MAPE": baseline_metrics["MAPE_Percent"],

                "XGBoost_R2": xgb_metrics["R2"],
                "Baseline_R2": baseline_metrics["R2"],

                "MAE_Improvement_Percent": (
                    (
                        baseline_metrics["MAE"] -
                        xgb_metrics["MAE"]
                    )
                    / baseline_metrics["MAE"]
                ) * 100
            }
        )

    return pd.DataFrame(asset_results)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def get_feature_importance(model, feature_names):

    importance = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": model.feature_importances_
        }
    )

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    return importance


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nXGBOOST VOLATILITY FORECASTING")
    print("=" * 65)

    # Step 1: Load datasets
    train, test = load_data()

    print("\nTraining rows:", len(train))
    print("Testing rows:", len(test))

    # Step 2: Prepare features
    X_train, X_test, y_train, y_test = prepare_features(
        train,
        test
    )

    print("\nTraining feature shape:", X_train.shape)
    print("Testing feature shape:", X_test.shape)

    # Step 3: Train model
    print("\nTraining XGBoost model...")

    model = train_model(
        X_train,
        y_train
    )

    print("Model training completed.")

    # Step 4: Generate predictions
    predictions = model.predict(X_test)

    # Step 5: Evaluate model against baseline
    results, comparison = evaluate_model(
        test,
        predictions
    )

    # Step 6: Per-asset evaluation
    per_asset = evaluate_per_asset(
        results
    )

    # Step 7: Feature importance
    importance = get_feature_importance(
        model,
        X_train.columns
    )

    # Step 8: Save predictions
    results.to_csv(
        OUTPUT_DIR / "volatility_predictions.csv",
        index=False
    )

    # Step 9: Save evaluation results
    comparison.to_csv(
        OUTPUT_DIR / "volatility_model_comparison.csv"
    )

    per_asset.to_csv(
        OUTPUT_DIR / "volatility_per_asset_metrics.csv",
        index=False
    )

    importance.to_csv(
        OUTPUT_DIR / "volatility_feature_importance.csv",
        index=False
    )

    # Step 10: Save model artifact
    joblib.dump(
        {
            "model": model,
            "numeric_features": NUMERIC_FEATURES,
            "asset_categories": sorted(train["Asset"].unique()),
            "feature_columns": list(X_train.columns),
            "target": TARGET
        },
        MODEL_DIR / "xgboost_volatility_model.pkl"
    )

    # Save the booster in XGBoost's portable JSON model format as well as
    # the Python bundle retained for backward compatibility.
    model.save_model(str(MODEL_DIR / "xgboost_volatility_model.json"))

    metadata = {
        "numeric_features": NUMERIC_FEATURES,
        "asset_categories": sorted(train["Asset"].unique()),
        "feature_columns": list(X_train.columns),
        "target": TARGET,
        "forecast_horizon_trading_days": 21,
        "training_data_cutoff": str(train["target_end_date"].max().date()),
        "model_format": "XGBoost JSON"
    }
    with (MODEL_DIR / "xgboost_volatility_model_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    print("\nOVERALL MODEL COMPARISON:")
    print(comparison.round(5).to_string())

    print("\nPER-ASSET PERFORMANCE:")
    print(per_asset.round(4).to_string(index=False))

    print("\nTOP 10 FEATURE IMPORTANCE:")
    print(importance.head(10).round(5).to_string(index=False))

    print("\nMODEL OUTPUTS:")
    print("- volatility_predictions.csv")
    print("- volatility_model_comparison.csv")
    print("- volatility_per_asset_metrics.csv")
    print("- volatility_feature_importance.csv")
    print("- xgboost_volatility_model.pkl (Python compatibility bundle)")
    print("- xgboost_volatility_model.json (portable XGBoost model)")
    print("- xgboost_volatility_model_metadata.json")

    print("\nXGBOOST VOLATILITY FORECASTING COMPLETED")


if __name__ == "__main__":
    main()
