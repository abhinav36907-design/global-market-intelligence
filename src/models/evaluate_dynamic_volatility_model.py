
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VOL_DIR = PROJECT_ROOT / "data" / "processed" / "volatility"

VALIDATION_DIR = VOL_DIR / "validation"

EXPERIMENT_DIR = VALIDATION_DIR / "model_comparison"

OUTPUT_DIR = VALIDATION_DIR / "dynamic_model"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    predictions = pd.read_csv(
        EXPERIMENT_DIR / "model_predictions.csv",
        parse_dates=["Date", "target_end_date"]
    )

    train = pd.read_csv(
        VALIDATION_DIR / "model_train.csv",
        parse_dates=["Date", "target_end_date"]
    )

    return predictions, train


# ============================================================
# CALCULATE TRAINING-ONLY THRESHOLDS
# ============================================================

def calculate_thresholds(train):

    # Switching threshold uses current trailing volatility.
    switching_threshold = train[
        "baseline_volatility"
    ].quantile(0.75)

    # Evaluation threshold identifies high future realized volatility.
    evaluation_threshold = train[
        "target_volatility"
    ].quantile(0.75)

    return switching_threshold, evaluation_threshold


# ============================================================
# CREATE DYNAMIC PREDICTIONS
# ============================================================

def create_dynamic_predictions(
    predictions,
    switching_threshold
):

    results = predictions.copy()

    # This information is available at forecast time.
    elevated_volatility = (
        results["baseline_volatility"]
        >= switching_threshold
    )

    # Select the model based on current trailing volatility.
    results["Dynamic_Prediction"] = np.where(
        elevated_volatility,
        results["Weighted_XGBoost"],
        results["Original_XGBoost"]
    )

    results["Selected_Model"] = np.where(
        elevated_volatility,
        "Weighted_XGBoost",
        "Original_XGBoost"
    )

    return results


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(group, prediction_column):

    actual = group["target_volatility"].to_numpy()

    predicted = group[prediction_column].to_numpy()

    baseline = group[
        "baseline_volatility"
    ].to_numpy()

    baseline_mae = mean_absolute_error(
        actual,
        baseline
    )

    model_mae = mean_absolute_error(
        actual,
        predicted
    )

    return {
        "Observations": len(group),
        "Actual_Mean": np.mean(actual),
        "Predicted_Mean": np.mean(predicted),
        "MAE": model_mae,
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
        "Forecast_Bias": np.mean(predicted - actual),
        "MAE_Improvement_vs_Baseline_Percent": (
            (baseline_mae - model_mae)
            / baseline_mae
        ) * 100
    }


# ============================================================
# OVERALL MODEL COMPARISON
# ============================================================

def compare_models(results):

    model_columns = {
        "Rolling_21d_Baseline": "baseline_volatility",
        "Original_XGBoost": "Original_XGBoost",
        "Weighted_XGBoost": "Weighted_XGBoost",
        "Regime_Aware_XGBoost": "Regime_Aware_XGBoost",
        "Dynamic_XGBoost": "Dynamic_Prediction"
    }

    comparison = []

    for model_name, prediction_column in model_columns.items():

        metrics = calculate_metrics(
            results,
            prediction_column
        )

        metrics["Model"] = model_name

        comparison.append(metrics)

    return pd.DataFrame(
        comparison
    ).set_index("Model")


# ============================================================
# CONDITION-BASED COMPARISON
# ============================================================

def compare_by_condition(
    results,
    evaluation_threshold
):

    results = results.copy()

    results["Volatility_Condition"] = np.where(
        results["target_volatility"] >= evaluation_threshold,
        "High_Volatility",
        "Normal_Volatility"
    )

    model_columns = {
        "Rolling_21d_Baseline": "baseline_volatility",
        "Original_XGBoost": "Original_XGBoost",
        "Weighted_XGBoost": "Weighted_XGBoost",
        "Regime_Aware_XGBoost": "Regime_Aware_XGBoost",
        "Dynamic_XGBoost": "Dynamic_Prediction"
    }

    comparison = []

    for condition, group in results.groupby(
        "Volatility_Condition"
    ):

        for model_name, prediction_column in model_columns.items():

            metrics = calculate_metrics(
                group,
                prediction_column
            )

            metrics["Condition"] = condition
            metrics["Model"] = model_name

            comparison.append(metrics)

    return pd.DataFrame(comparison)


# ============================================================
# PER-ASSET COMPARISON
# ============================================================

def compare_by_asset(results):

    model_columns = {
        "Original_XGBoost": "Original_XGBoost",
        "Weighted_XGBoost": "Weighted_XGBoost",
        "Regime_Aware_XGBoost": "Regime_Aware_XGBoost",
        "Dynamic_XGBoost": "Dynamic_Prediction"
    }

    comparison = []

    for asset, group in results.groupby("Asset"):

        for model_name, prediction_column in model_columns.items():

            metrics = calculate_metrics(
                group,
                prediction_column
            )

            metrics["Asset"] = asset
            metrics["Model"] = model_name

            comparison.append(metrics)

    return pd.DataFrame(comparison)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nDYNAMIC VOLATILITY MODEL EVALUATION")
    print("=" * 70)

    # Step 1: Load data
    predictions, train = load_data()

    print("\nValidation observations:", len(predictions))
    print("Training observations:", len(train))

    # Step 2: Calculate training-only thresholds
    (
        switching_threshold,
        evaluation_threshold
    ) = calculate_thresholds(train)

    # Step 3: Generate dynamic predictions
    results = create_dynamic_predictions(
        predictions,
        switching_threshold
    )

    # Step 4: Overall comparison
    overall = compare_models(results)

    # Step 5: High and normal volatility comparison
    condition_results = compare_by_condition(
        results,
        evaluation_threshold
    )

    # Step 6: Asset-level comparison
    asset_results = compare_by_asset(results)

    # Step 7: Model selection frequency
    selection_frequency = (
        results["Selected_Model"]
        .value_counts()
        .rename_axis("Selected_Model")
        .reset_index(name="Observations")
    )

    selection_frequency["Percentage"] = (
        selection_frequency["Observations"]
        / len(results) * 100
    )

    # Step 8: Save results
    results.to_csv(
        OUTPUT_DIR / "dynamic_predictions.csv",
        index=False
    )

    overall.to_csv(
        OUTPUT_DIR / "dynamic_overall_comparison.csv"
    )

    condition_results.to_csv(
        OUTPUT_DIR / "dynamic_condition_comparison.csv",
        index=False
    )

    asset_results.to_csv(
        OUTPUT_DIR / "dynamic_asset_comparison.csv",
        index=False
    )

    selection_frequency.to_csv(
        OUTPUT_DIR / "dynamic_model_selection_frequency.csv",
        index=False
    )

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    print("\nTRAINING-DERIVED SWITCHING THRESHOLD:")
    print(round(switching_threshold, 5))

    print("\nTRAINING-DERIVED HIGH-VOLATILITY THRESHOLD:")
    print(round(evaluation_threshold, 5))

    print("\nDYNAMIC MODEL SELECTION FREQUENCY:")
    print(selection_frequency.round(3).to_string(index=False))

    print("\nOVERALL MODEL COMPARISON:")
    print(overall.round(5).to_string())

    print("\nPERFORMANCE BY VOLATILITY CONDITION:")
    print(
        condition_results.round(5).to_string(index=False)
    )

    print("\nPER-ASSET MODEL COMPARISON:")
    print(
        asset_results.round(4).to_string(index=False)
    )

    print("\nOUTPUT FILES:")
    print("- dynamic_predictions.csv")
    print("- dynamic_overall_comparison.csv")
    print("- dynamic_condition_comparison.csv")
    print("- dynamic_asset_comparison.csv")
    print("- dynamic_model_selection_frequency.csv")

    print("\nDYNAMIC VOLATILITY MODEL EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
