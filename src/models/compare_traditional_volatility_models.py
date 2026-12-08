
import warnings
import numpy as np
import pandas as pd

from pathlib import Path
from arch import arch_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VOL_DIR = PROJECT_ROOT / "data" / "processed" / "volatility"
VALIDATION_DIR = VOL_DIR / "validation"

OUTPUT_DIR = VALIDATION_DIR / "traditional_model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZON = 21
ANNUALIZATION_FACTOR = 252
EWMA_LAMBDA = 0.94

TRAIN_FILE = VALIDATION_DIR / "model_train.csv"
VALIDATION_FILE = VALIDATION_DIR / "model_validation.csv"
FULL_DATA_FILE = VOL_DIR / "volatility_dataset.csv"

XGBOOST_PREDICTIONS_FILE = (
    VALIDATION_DIR
    / "model_comparison"
    / "model_predictions.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    train = pd.read_csv(
        TRAIN_FILE,
        parse_dates=["Date", "target_end_date"]
    )

    validation = pd.read_csv(
        VALIDATION_FILE,
        parse_dates=["Date", "target_end_date"]
    )

    full_data = pd.read_csv(
        FULL_DATA_FILE,
        parse_dates=["Date", "target_end_date"]
    )

    xgb_predictions = pd.read_csv(
        XGBOOST_PREDICTIONS_FILE,
        parse_dates=["Date", "target_end_date"]
    )

    return train, validation, full_data, xgb_predictions


# ============================================================
# PREPARE TRAINING RETURNS
# ============================================================

def prepare_training_returns(train):

    training_returns = {}

    for asset, group in train.groupby("Asset"):

        group = group.sort_values("Date")

        returns = (
            group["return_1d"]
            .dropna()
            .astype(float)
        )

        training_returns[asset] = returns

    return training_returns


# ============================================================
# FIT GARCH(1,1) PARAMETERS
# ============================================================

def fit_garch_models(training_returns):

    garch_parameters = {}
    garch_initial_variances = {}

    print("\nFITTING GARCH(1,1) MODELS")
    print("=" * 60)

    for asset, returns in training_returns.items():

        # Scale returns by 100 for numerical stability.
        scaled_returns = returns * 100

        model = arch_model(
            scaled_returns,
            mean="Zero",
            vol="GARCH",
            p=1,
            q=1,
            dist="normal",
            rescale=False
        )

        fitted_model = model.fit(
            disp="off",
            show_warning=False
        )

        params = fitted_model.params

        omega = float(params["omega"])
        alpha = float(params["alpha[1]"])
        beta = float(params["beta[1]"])

        if alpha + beta >= 1:
            print(
                f"WARNING: {asset} has a non-stationary "
                "estimated GARCH variance process."
            )

        garch_parameters[asset] = {
            "omega": omega,
            "alpha": alpha,
            "beta": beta
        }

        garch_initial_variances[asset] = float(
            fitted_model.conditional_volatility.iloc[-1] ** 2
        )

        print(
            f"{asset}: "
            f"omega={omega:.6f}, "
            f"alpha={alpha:.4f}, "
            f"beta={beta:.4f}"
        )

    return garch_parameters, garch_initial_variances


# ============================================================
# INITIALIZE EWMA VARIANCE
# ============================================================

def calculate_initial_ewma_variances(training_returns):

    initial_variances = {}

    for asset, returns in training_returns.items():

        returns_scaled = returns.to_numpy() * 100

        variance = np.var(
            returns_scaled,
            ddof=1
        )

        for daily_return in returns_scaled:

            variance = (
                EWMA_LAMBDA * variance
                + (1 - EWMA_LAMBDA) * daily_return ** 2
            )

        initial_variances[asset] = float(variance)

    return initial_variances


# ============================================================
# GENERATE EWMA AND GARCH FORECASTS
# ============================================================

def generate_traditional_forecasts(
    train,
    validation,
    full_data,
    garch_parameters,
    garch_initial_variances,
    ewma_initial_variances
):

    forecasts = []

    training_cutoff = train["Date"].max()

    validation_keys = set(
        zip(
            validation["Date"],
            validation["Asset"]
        )
    )

    print("\nGENERATING CHRONOLOGICAL FORECASTS")
    print("=" * 60)

    for asset in sorted(validation["Asset"].unique()):

        params = garch_parameters[asset]

        omega = params["omega"]
        alpha = params["alpha"]
        beta = params["beta"]

        garch_variance = garch_initial_variances[asset]
        ewma_variance = ewma_initial_variances[asset]

        asset_data = full_data[
            (full_data["Asset"] == asset)
            & (full_data["Date"] > training_cutoff)
        ].sort_values("Date")

        for row in asset_data.itertuples(index=False):

            daily_return = float(row.return_1d) * 100

            # Update variance using information available
            # through the current forecast date.
            garch_variance = (
                omega
                + alpha * daily_return ** 2
                + beta * garch_variance
            )

            ewma_variance = (
                EWMA_LAMBDA * ewma_variance
                + (1 - EWMA_LAMBDA) * daily_return ** 2
            )

            if (row.Date, asset) not in validation_keys:
                continue

            # EWMA expected future variance is constant
            # under the standard EWMA forecasting assumption.
            ewma_forecast_variance = ewma_variance

            # GARCH multi-step expected variance forecast.
            future_variances = []

            next_variance = garch_variance

            for step in range(1, HORIZON + 1):

                next_variance = (
                    omega
                    + (alpha + beta) * next_variance
                )

                future_variances.append(next_variance)

            garch_forecast_variance = np.mean(
                future_variances
            )

            # Convert scaled daily variance into
            # annualized decimal volatility.
            ewma_forecast = np.sqrt(
                ewma_forecast_variance
                / 10000
                * ANNUALIZATION_FACTOR
            )

            garch_forecast = np.sqrt(
                garch_forecast_variance
                / 10000
                * ANNUALIZATION_FACTOR
            )

            forecasts.append({
                "Date": row.Date,
                "Asset": asset,
                "EWMA_Forecast": ewma_forecast,
                "GARCH_Forecast": garch_forecast
            })

    return pd.DataFrame(forecasts)


# ============================================================
# EVALUATION METRICS
# ============================================================

def calculate_metrics(group, prediction_column):

    actual = group["target_volatility"].to_numpy()
    predicted = group[prediction_column].to_numpy()

    baseline = group["baseline_volatility"].to_numpy()

    model_mae = mean_absolute_error(
        actual,
        predicted
    )

    baseline_mae = mean_absolute_error(
        actual,
        baseline
    )

    return {
        "Observations": len(group),
        "MAE": model_mae,
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
        "Forecast_Bias": np.mean(predicted - actual),
        "MAE_Improvement_vs_Rolling_Baseline_Percent": (
            (baseline_mae - model_mae)
            / baseline_mae
        ) * 100
    }


# ============================================================
# MAIN COMPARISON
# ============================================================

def main():

    print("\nTRADITIONAL VOLATILITY MODEL COMPARISON")
    print("=" * 70)

    train, validation, full_data, xgb_predictions = load_data()

    print("\nTraining observations:", len(train))
    print("Validation observations:", len(validation))
    print("Full dataset observations:", len(full_data))

    training_returns = prepare_training_returns(train)

    garch_parameters, garch_initial_variances = (
        fit_garch_models(training_returns)
    )

    ewma_initial_variances = (
        calculate_initial_ewma_variances(training_returns)
    )

    traditional_forecasts = generate_traditional_forecasts(
        train,
        validation,
        full_data,
        garch_parameters,
        garch_initial_variances,
        ewma_initial_variances
    )

    # Merge with validation targets.
    actuals = validation[
        [
            "Date",
            "Asset",
            "target_volatility",
            "baseline_volatility"
        ]
    ]

    results = actuals.merge(
        traditional_forecasts,
        on=["Date", "Asset"],
        how="inner",
        validate="one_to_one"
    )

    # Merge existing XGBoost predictions.
    xgb_columns = [
        "Date",
        "Asset",
        "Original_XGBoost"
    ]

    results = results.merge(
        xgb_predictions[xgb_columns],
        on=["Date", "Asset"],
        how="inner",
        validate="one_to_one"
    )

    if len(results) != len(validation):
        raise ValueError(
            "Forecast merge mismatch. "
            f"Expected {len(validation)} rows, got {len(results)}."
        )

    model_columns = {
        "Rolling_21d_Baseline": "baseline_volatility",
        "EWMA": "EWMA_Forecast",
        "GARCH_1_1": "GARCH_Forecast",
        "Original_XGBoost": "Original_XGBoost"
    }

    comparison = []

    for model_name, prediction_column in model_columns.items():

        metrics = calculate_metrics(
            results,
            prediction_column
        )

        metrics["Model"] = model_name

        comparison.append(metrics)

    comparison_df = (
        pd.DataFrame(comparison)
        .set_index("Model")
    )

    # Per-asset comparison.
    asset_results = []

    for asset, group in results.groupby("Asset"):

        for model_name, prediction_column in model_columns.items():

            metrics = calculate_metrics(
                group,
                prediction_column
            )

            metrics["Asset"] = asset
            metrics["Model"] = model_name

            asset_results.append(metrics)

    asset_comparison = pd.DataFrame(asset_results)

    # Save outputs.
    results.to_csv(
        OUTPUT_DIR / "traditional_model_predictions.csv",
        index=False
    )

    comparison_df.to_csv(
        OUTPUT_DIR / "traditional_model_comparison.csv"
    )

    asset_comparison.to_csv(
        OUTPUT_DIR / "traditional_model_per_asset.csv",
        index=False
    )

    # Display results.
    print("\nOVERALL MODEL COMPARISON")
    print("=" * 70)
    print(comparison_df.round(5).to_string())

    print("\nPER-ASSET MODEL COMPARISON")
    print("=" * 70)
    print(asset_comparison.round(4).to_string(index=False))

    print("\nOUTPUT FILES:")
    print("- traditional_model_predictions.csv")
    print("- traditional_model_comparison.csv")
    print("- traditional_model_per_asset.csv")

    print("\nTRADITIONAL MODEL COMPARISON COMPLETED")


if __name__ == "__main__":
    main()
