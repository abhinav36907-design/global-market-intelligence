
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "volatility"

OUTPUT_DIR = DATA_DIR / "validation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    predictions = pd.read_csv(
        DATA_DIR / "volatility_predictions.csv",
        parse_dates=["Date", "target_end_date"]
    )

    train = pd.read_csv(
        DATA_DIR / "volatility_train.csv",
        parse_dates=["Date", "target_end_date"]
    )

    return predictions, train


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(group):

    actual = group["Actual_Volatility"]
    predicted = group["XGBoost_Prediction"]
    baseline = group["Baseline_Prediction"]

    xgb_mae = mean_absolute_error(
        actual,
        predicted
    )

    baseline_mae = mean_absolute_error(
        actual,
        baseline
    )

    xgb_rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(actual, baseline)
    )

    bias = (predicted - actual).mean()

    mean_actual = actual.mean()
    mean_predicted = predicted.mean()

    calibration_ratio = (
        mean_predicted / mean_actual
        if mean_actual != 0 else np.nan
    )

    improvement = (
        (baseline_mae - xgb_mae) / baseline_mae * 100
        if baseline_mae != 0 else np.nan
    )

    return {
        "Observations": len(group),
        "Actual_Mean": mean_actual,
        "Predicted_Mean": mean_predicted,
        "Baseline_Mean": baseline.mean(),
        "XGBoost_MAE": xgb_mae,
        "Baseline_MAE": baseline_mae,
        "XGBoost_RMSE": xgb_rmse,
        "Baseline_RMSE": baseline_rmse,
        "XGBoost_R2": r2_score(actual, predicted),
        "Forecast_Bias": bias,
        "Calibration_Ratio": calibration_ratio,
        "MAE_Improvement_Percent": improvement
    }


# ============================================================
# YEAR-WISE VALIDATION
# ============================================================

def validate_by_year(predictions):

    predictions = predictions.copy()

    predictions["Year"] = (
        predictions["Date"].dt.year
    )

    results = []

    for year, group in predictions.groupby("Year"):

        metrics = calculate_metrics(group)

        metrics["Year"] = year

        results.append(metrics)

    return pd.DataFrame(results).set_index("Year")


# ============================================================
# FORECAST BIAS ANALYSIS
# ============================================================

def analyze_forecast_bias(predictions):

    results = predictions.copy()

    results["Forecast_Error"] = (
        results["XGBoost_Prediction"]
        - results["Actual_Volatility"]
    )

    results["Absolute_Error"] = (
        results["Forecast_Error"].abs()
    )

    results["Percentage_Error"] = (
        results["Forecast_Error"]
        / results["Actual_Volatility"]
    ) * 100

    overall = pd.DataFrame(
        {
            "Value": [
                results["Forecast_Error"].mean(),
                results["Absolute_Error"].mean(),
                results["Percentage_Error"].mean(),
                results["XGBoost_Prediction"].mean(),
                results["Actual_Volatility"].mean()
            ]
        },
        index=[
            "Mean_Forecast_Bias",
            "Mean_Absolute_Error",
            "Mean_Percentage_Error",
            "Mean_Predicted_Volatility",
            "Mean_Actual_Volatility"
        ]
    )

    asset_bias = results.groupby("Asset").agg(
        Mean_Forecast_Bias=("Forecast_Error", "mean"),
        Mean_Absolute_Error=("Absolute_Error", "mean"),
        Mean_Actual_Volatility=("Actual_Volatility", "mean"),
        Mean_Predicted_Volatility=("XGBoost_Prediction", "mean")
    )

    return overall, asset_bias, results


# ============================================================
# HIGH-VOLATILITY VALIDATION
# ============================================================

def validate_high_volatility(predictions, train):

    # Define high volatility using training data only
    high_vol_threshold = train[
        "target_volatility"
    ].quantile(0.75)

    results = predictions.copy()

    results["Volatility_Condition"] = np.where(
        results["Actual_Volatility"] >= high_vol_threshold,
        "High Volatility",
        "Normal Volatility"
    )

    condition_results = []

    for condition, group in results.groupby(
        "Volatility_Condition"
    ):

        metrics = calculate_metrics(group)

        metrics["Condition"] = condition

        condition_results.append(metrics)

    condition_summary = pd.DataFrame(
        condition_results
    ).set_index("Condition")

    return high_vol_threshold, condition_summary, results


# ============================================================
# PER-ASSET VALIDATION
# ============================================================

def validate_by_asset(predictions):

    results = []

    for asset, group in predictions.groupby("Asset"):

        metrics = calculate_metrics(group)

        metrics["Asset"] = asset

        results.append(metrics)

    return pd.DataFrame(results).set_index("Asset")


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nVOLATILITY MODEL ROBUSTNESS VALIDATION")
    print("=" * 70)

    predictions, train = load_data()

    print("\nLoaded predictions:", len(predictions))
    print("Loaded training observations:", len(train))

    # --------------------------------------------------------
    # 1. YEAR-WISE VALIDATION
    # --------------------------------------------------------

    yearly_results = validate_by_year(
        predictions
    )

    yearly_results.to_csv(
        OUTPUT_DIR / "yearly_validation.csv"
    )

    print("\nYEAR-WISE PERFORMANCE:")
    print(yearly_results.round(4).to_string())

    # --------------------------------------------------------
    # 2. FORECAST BIAS
    # --------------------------------------------------------

    overall_bias, asset_bias, error_data = (
        analyze_forecast_bias(predictions)
    )

    overall_bias.to_csv(
        OUTPUT_DIR / "overall_forecast_bias.csv"
    )

    asset_bias.to_csv(
        OUTPUT_DIR / "asset_forecast_bias.csv"
    )

    error_data.to_csv(
        OUTPUT_DIR / "forecast_error_analysis.csv",
        index=False
    )

    print("\nOVERALL FORECAST BIAS:")
    print(overall_bias.round(5).to_string())

    print("\nFORECAST BIAS BY ASSET:")
    print(asset_bias.round(5).to_string())

    # --------------------------------------------------------
    # 3. HIGH-VOLATILITY VALIDATION
    # --------------------------------------------------------

    threshold, condition_results, classified_data = (
        validate_high_volatility(
            predictions,
            train
        )
    )

    condition_results.to_csv(
        OUTPUT_DIR / "volatility_condition_validation.csv"
    )

    classified_data.to_csv(
        OUTPUT_DIR / "classified_volatility_predictions.csv",
        index=False
    )

    print("\nHIGH-VOLATILITY THRESHOLD:")
    print(round(threshold, 5))

    print("\nPERFORMANCE BY VOLATILITY CONDITION:")
    print(condition_results.round(5).to_string())

    # --------------------------------------------------------
    # 4. PER-ASSET VALIDATION
    # --------------------------------------------------------

    asset_results = validate_by_asset(
        predictions
    )

    asset_results.to_csv(
        OUTPUT_DIR / "asset_robustness_validation.csv"
    )

    print("\nPER-ASSET ROBUSTNESS:")
    print(asset_results.round(4).to_string())

    # --------------------------------------------------------
    # 5. FINAL DIAGNOSTICS
    # --------------------------------------------------------

    positive_bias = (
        error_data["Forecast_Error"] > 0
    ).mean() * 100

    negative_bias = (
        error_data["Forecast_Error"] < 0
    ).mean() * 100

    print("\nFINAL DIAGNOSTICS:")
    print(
        f"Forecasts above actual volatility: "
        f"{positive_bias:.2f}%"
    )

    print(
        f"Forecasts below actual volatility: "
        f"{negative_bias:.2f}%"
    )

    print(
        f"High-volatility training threshold: "
        f"{threshold:.4f}"
    )

    print("\nOUTPUT FILES:")
    print("- yearly_validation.csv")
    print("- overall_forecast_bias.csv")
    print("- asset_forecast_bias.csv")
    print("- forecast_error_analysis.csv")
    print("- volatility_condition_validation.csv")
    print("- classified_volatility_predictions.csv")
    print("- asset_robustness_validation.csv")

    print("\nVOLATILITY ROBUSTNESS VALIDATION COMPLETED")


if __name__ == "__main__":
    main()
