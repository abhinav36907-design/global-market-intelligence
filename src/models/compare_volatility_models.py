
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

VOL_DIR = DATA_DIR / "volatility"
VALIDATION_DIR = VOL_DIR / "validation"

FEATURE_DIR = DATA_DIR / "features"

MODEL_DIR = (
    PROJECT_ROOT / "data" / "models" / "volatility" / "experiments"
)

OUTPUT_DIR = VALIDATION_DIR / "model_comparison"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
HIGH_VOL_WEIGHT = 3.0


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

REGIME_FEATURES = [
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

TARGET = "target_volatility"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    train = pd.read_csv(
        VALIDATION_DIR / "model_train.csv",
        parse_dates=["Date", "target_end_date"]
    )

    validation = pd.read_csv(
        VALIDATION_DIR / "model_validation.csv",
        parse_dates=["Date", "target_end_date"]
    )

    regime_features = pd.read_csv(
        FEATURE_DIR / "market_regime_features.csv",
        parse_dates=["Date"],
        index_col="Date"
    )

    return train, validation, regime_features


# ============================================================
# FIT REGIME MODEL WITHOUT FUTURE INFORMATION
# ============================================================

def create_historical_regimes(
    train,
    validation,
    regime_features
):

    # Use only dates available in the volatility training period.
    regime_training_end = train["Date"].max()

    regime_training_data = regime_features.loc[
        regime_features.index <= regime_training_end,
        REGIME_FEATURES
    ].dropna()

    if len(regime_training_data) == 0:
        raise ValueError(
            "No historical regime training data available."
        )

    # Fit scaler only on historical training features.
    scaler = StandardScaler()

    scaled_training = scaler.fit_transform(
        regime_training_data
    )

    # Fit K-Means only on historical training features.
    regime_model = KMeans(
        n_clusters=2,
        random_state=RANDOM_STATE,
        n_init=20,
        max_iter=500
    )

    regime_model.fit(scaled_training)

    # Map clusters using training centroids only.
    centroids = pd.DataFrame(
        regime_model.cluster_centers_,
        columns=REGIME_FEATURES
    )

    bearish_cluster = int(
        centroids["spy_momentum_63d"].idxmin()
    )

    bullish_cluster = int(
        centroids["spy_momentum_63d"].idxmax()
    )

    regime_mapping = {
        bearish_cluster: "Bearish",
        bullish_cluster: "Bullish"
    }

    # Assign historical and validation dates.
    all_scaled = scaler.transform(
        regime_features[REGIME_FEATURES]
    )

    all_labels = regime_model.predict(
        all_scaled
    )

    regime_series = pd.Series(
        all_labels,
        index=regime_features.index,
        name="Cluster_ID"
    )

    regime_series = regime_series.map(
        regime_mapping
    )

    regime_series.name = "Market_Regime"

    # Attach regime labels to volatility observations.
    train = train.copy()
    validation = validation.copy()

    train["Market_Regime"] = train["Date"].map(
        regime_series
    )

    validation["Market_Regime"] = validation["Date"].map(
        regime_series
    )

    # Earlier volatility observations have no regime features.
    # Remove them from both model experiments for fair comparison.
    train = train.dropna(
        subset=["Market_Regime"]
    ).copy()

    if validation["Market_Regime"].isna().any():
        raise ValueError(
            "Missing market regimes in validation data."
        )

    print("\nHISTORICAL REGIME MODEL:")
    print("Training feature cutoff:", regime_training_end)
    print("Regime observations:", len(regime_training_data))
    print("Regime mapping:", regime_mapping)

    print("\nREGIME DISTRIBUTION IN MODEL TRAINING:")
    print(train.groupby("Market_Regime").size())

    print("\nREGIME DISTRIBUTION IN VALIDATION:")
    print(validation.groupby("Market_Regime").size())

    return (
        train,
        validation,
        scaler,
        regime_model,
        regime_mapping
    )


# ============================================================
# PREPARE MODEL FEATURES
# ============================================================

def prepare_features(train, validation, include_regime=False):

    X_train_numeric = train[
        NUMERIC_FEATURES
    ].copy()

    X_validation_numeric = validation[
        NUMERIC_FEATURES
    ].copy()

    # Asset identity
    train_assets = pd.get_dummies(
        train["Asset"],
        prefix="Asset",
        dtype=float
    )

    validation_assets = pd.get_dummies(
        validation["Asset"],
        prefix="Asset",
        dtype=float
    )

    validation_assets = validation_assets.reindex(
        columns=train_assets.columns,
        fill_value=0
    )

    X_train = pd.concat(
        [X_train_numeric, train_assets],
        axis=1
    )

    X_validation = pd.concat(
        [X_validation_numeric, validation_assets],
        axis=1
    )

    # Add historical market regime information when requested.
    if include_regime:

        train_regimes = pd.get_dummies(
            train["Market_Regime"],
            prefix="Regime",
            dtype=float
        )

        validation_regimes = pd.get_dummies(
            validation["Market_Regime"],
            prefix="Regime",
            dtype=float
        )

        validation_regimes = validation_regimes.reindex(
            columns=train_regimes.columns,
            fill_value=0
        )

        X_train = pd.concat(
            [X_train, train_regimes],
            axis=1
        )

        X_validation = pd.concat(
            [X_validation, validation_regimes],
            axis=1
        )

    y_train = train[TARGET]
    y_validation = validation[TARGET]

    return (
        X_train,
        X_validation,
        y_train,
        y_validation
    )


# ============================================================
# MODEL CONFIGURATION
# ============================================================

def create_model():

    return XGBRegressor(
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


# ============================================================
# TRAIN THREE MODELS
# ============================================================

def train_models(
    X_train,
    X_validation,
    y_train,
    y_validation
):

    models = {}

    # Model 1: Original XGBoost
    print("\nTraining original XGBoost...")

    original_model = create_model()

    original_model.fit(
        X_train,
        y_train,
        verbose=False
    )

    models["Original_XGBoost"] = original_model

    # Model 2: Weighted XGBoost
    print("\nTraining volatility-weighted XGBoost...")

    threshold = y_train.quantile(0.75)

    sample_weights = np.where(
        y_train >= threshold,
        HIGH_VOL_WEIGHT,
        1.0
    )

    weighted_model = create_model()

    weighted_model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
        verbose=False
    )

    models["Weighted_XGBoost"] = weighted_model

    # Model 3: Regime-aware XGBoost
    print("\nTraining regime-aware XGBoost...")

    (
        X_regime_train,
        X_regime_validation,
        y_regime_train,
        y_regime_validation
    ) = prepare_features(
        TRAIN_DATA,
        VALIDATION_DATA,
        include_regime=True
    )

    regime_model = create_model()

    regime_model.fit(
        X_regime_train,
        y_regime_train,
        verbose=False
    )

    models["Regime_Aware_XGBoost"] = regime_model

    predictions = {
        "Original_XGBoost": original_model.predict(
            X_validation
        ),

        "Weighted_XGBoost": weighted_model.predict(
            X_validation
        ),

        "Regime_Aware_XGBoost": regime_model.predict(
            X_regime_validation
        )
    }

    feature_sets = {
        "Original_XGBoost": list(X_train.columns),
        "Weighted_XGBoost": list(X_train.columns),
        "Regime_Aware_XGBoost": list(X_regime_train.columns)
    }

    return models, predictions, threshold, feature_sets


# ============================================================
# EVALUATION
# ============================================================

def calculate_metrics(actual, predicted, baseline):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    baseline_mae = mean_absolute_error(
        actual,
        baseline
    )

    return {
        "Observations": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2_score(actual, predicted),
        "Forecast_Bias": np.mean(predicted - actual),
        "MAE_Improvement_vs_Baseline_Percent": (
            (baseline_mae - mae) / baseline_mae
        ) * 100
    }


def evaluate_models(validation, predictions, threshold):

    actual = validation[TARGET].to_numpy()

    baseline = validation[
        "baseline_volatility"
    ].to_numpy()

    results = []

    # Evaluate the rolling baseline.
    baseline_metrics = calculate_metrics(
        actual,
        baseline,
        baseline
    )

    baseline_metrics["Model"] = "Rolling_21d_Baseline"

    results.append(baseline_metrics)

    # Evaluate all XGBoost models.
    for model_name, prediction in predictions.items():

        prediction = np.maximum(
            prediction,
            0
        )

        predictions[model_name] = prediction

        metrics = calculate_metrics(
            actual,
            prediction,
            baseline
        )

        metrics["Model"] = model_name

        results.append(metrics)

    overall = pd.DataFrame(
        results
    ).set_index("Model")

    # High-volatility condition defined from training data.
    high_mask = actual >= threshold
    normal_mask = ~high_mask

    condition_results = []

    for condition, mask in [
        ("High_Volatility", high_mask),
        ("Normal_Volatility", normal_mask)
    ]:

        for model_name, prediction in {
            "Rolling_21d_Baseline": baseline,
            **predictions
        }.items():

            metrics = calculate_metrics(
                actual[mask],
                prediction[mask],
                baseline[mask]
            )

            metrics["Condition"] = condition
            metrics["Model"] = model_name

            condition_results.append(metrics)

    condition_summary = pd.DataFrame(
        condition_results
    )

    return overall, condition_summary, predictions


# ============================================================
# SAVE MODELS AND RESULTS
# ============================================================

def save_outputs(
    models,
    predictions,
    feature_sets,
    validation,
    overall,
    condition_summary,
    scaler,
    regime_model,
    regime_mapping
):

    prediction_output = validation[
        [
            "Date",
            "target_end_date",
            "Asset",
            "Market_Regime",
            TARGET,
            "baseline_volatility"
        ]
    ].copy()

    prediction_output["Original_XGBoost"] = predictions[
        "Original_XGBoost"
    ]

    prediction_output["Weighted_XGBoost"] = predictions[
        "Weighted_XGBoost"
    ]

    prediction_output["Regime_Aware_XGBoost"] = predictions[
        "Regime_Aware_XGBoost"
    ]

    prediction_output.to_csv(
        OUTPUT_DIR / "model_predictions.csv",
        index=False
    )

    overall.to_csv(
        OUTPUT_DIR / "overall_model_comparison.csv"
    )

    condition_summary.to_csv(
        OUTPUT_DIR / "condition_model_comparison.csv",
        index=False
    )

    # Save all three trained models.
    for model_name, model in models.items():

        joblib.dump(
            {
                "model": model,
                "feature_columns": feature_sets[model_name],
                "numeric_features": NUMERIC_FEATURES,
                "asset_categories": sorted(
                    validation["Asset"].unique()
                ),
                "model_name": model_name
            },
            MODEL_DIR / f"{model_name}.pkl"
        )

    # Save regime preprocessing separately.
    joblib.dump(
        {
            "scaler": scaler,
            "regime_model": regime_model,
            "regime_mapping": regime_mapping,
            "feature_columns": REGIME_FEATURES
        },
        MODEL_DIR / "historical_regime_preprocessor.pkl"
    )


# ============================================================
# MAIN
# ============================================================

# Global references used by the three-model training function.
TRAIN_DATA = None
VALIDATION_DATA = None


def main():

    global TRAIN_DATA, VALIDATION_DATA

    print("\nVOLATILITY MODEL EXPERIMENTS")
    print("=" * 70)

    # Step 1: Load data
    train, validation, regime_features = load_data()

    print("\nInitial training rows:", len(train))
    print("Initial validation rows:", len(validation))

    # Step 2: Fit historical regime model.
    (
        train,
        validation,
        scaler,
        historical_regime_model,
        regime_mapping
    ) = create_historical_regimes(
        train,
        validation,
        regime_features
    )

    TRAIN_DATA = train
    VALIDATION_DATA = validation

    # Step 3: Prepare original model features.
    (
        X_train,
        X_validation,
        y_train,
        y_validation
    ) = prepare_features(
        train,
        validation,
        include_regime=False
    )

    print("\nFINAL COMMON TRAINING ROWS:", len(train))
    print("FINAL VALIDATION ROWS:", len(validation))
    print("Training feature shape:", X_train.shape)
    print("Validation feature shape:", X_validation.shape)

    # Step 4: Train models.
    (
        models,
        predictions,
        threshold,
        feature_sets
    ) = train_models(
        X_train,
        X_validation,
        y_train,
        y_validation
    )

    # Step 5: Evaluate models.
    overall, condition_summary, predictions = evaluate_models(
        validation,
        predictions,
        threshold
    )

    # Step 6: Save models and results.
    save_outputs(
        models,
        predictions,
        feature_sets,
        validation,
        overall,
        condition_summary,
        scaler,
        historical_regime_model,
        regime_mapping
    )

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    print("\nHIGH-VOLATILITY TRAINING THRESHOLD:")
    print(round(threshold, 5))

    print("\nOVERALL MODEL COMPARISON:")
    print(overall.round(5).to_string())

    print("\nPERFORMANCE BY VOLATILITY CONDITION:")
    print(
        condition_summary.round(5).to_string(index=False)
    )

    print("\nSAVED MODELS:")
    print("- Original_XGBoost.pkl")
    print("- Weighted_XGBoost.pkl")
    print("- Regime_Aware_XGBoost.pkl")
    print("- historical_regime_preprocessor.pkl")

    print("\nSAVED RESULTS:")
    print("- model_predictions.csv")
    print("- overall_model_comparison.csv")
    print("- condition_model_comparison.csv")

    print("\nVOLATILITY MODEL EXPERIMENTS COMPLETED")


if __name__ == "__main__":
    main()
