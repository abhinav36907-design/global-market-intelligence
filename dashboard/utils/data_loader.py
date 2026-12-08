
from pathlib import Path
import pandas as pd


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Existing processed data files
DATA_FILES = {
    "market_prices": "data/processed/global_market_prices.csv",
    "daily_returns": "data/processed/daily_returns.csv",
    "performance_metrics": "data/processed/eda/performance_metrics.csv",
    "correlation_matrix": "data/processed/eda/correlation_matrix.csv",

    "regime_labels": "data/processed/regime/all_market_regime_labels.csv",
    "regime_summary": "data/processed/regime/final_regime_summary.csv",
    "regime_transitions": "data/processed/regime/regime_transition_matrix.csv",

    "volatility_predictions": "data/processed/volatility/volatility_predictions.csv",
    "volatility_comparison": "data/processed/volatility/volatility_model_comparison.csv",
    "volatility_importance": "data/processed/volatility/volatility_feature_importance.csv",

    "portfolio_returns": "data/processed/portfolio/portfolio_returns.csv",
    "portfolio_performance": "data/processed/portfolio/backtest/backtest_performance.csv",
    "portfolio_wealth": "data/processed/portfolio/backtest/portfolio_wealth.csv",
    "daily_backtest_returns": "data/processed/portfolio/backtest/daily_backtest_returns.csv",

    "historical_var_cvar": "data/processed/risk/historical_var_cvar.csv",
    "parametric_var": "data/processed/risk/parametric_var.csv",
    "rolling_risk": "data/processed/risk/rolling_risk_metrics.csv",
    "stress_tests": "data/processed/risk/historical_stress_tests.csv",
    "risk_contribution": "data/processed/risk/component_risk_contribution.csv",
    "portfolio_concentration": "data/processed/risk/portfolio_concentration.csv",
    "var_backtest": "data/processed/risk/var_backtest/var_backtest_summary.csv",

    "asset_summary": "data/processed/portfolio/portfolio_asset_summary.csv",
}


def load_csv(file_path):
    """Load a CSV file and return a Pandas DataFrame."""

    full_path = PROJECT_ROOT / file_path

    if not full_path.exists():
        raise FileNotFoundError(
            f"File not found: {full_path}"
        )

    return pd.read_csv(full_path)


def load_dashboard_data():
    """Load all dashboard datasets that are available."""

    loaded_data = {}
    missing_files = {}
    failed_files = {}

    for name, path in DATA_FILES.items():

        try:
            loaded_data[name] = load_csv(path)

        except FileNotFoundError as error:
            missing_files[name] = str(error)

        except Exception as error:
            failed_files[name] = str(error)

    return loaded_data, missing_files, failed_files


def print_data_report():
    """Print a diagnostic report for dashboard datasets."""

    loaded_data, missing_files, failed_files = load_dashboard_data()

    print("=" * 70)
    print("GLOBAL MARKET INTELLIGENCE - DATA LOADER REPORT")
    print("=" * 70)

    print(f"\nProject root: {PROJECT_ROOT}")

    print("\nSUCCESSFULLY LOADED DATASETS:")

    for name, df in loaded_data.items():
        print(
            f"{name:28} "
            f"Rows: {df.shape[0]:6} | "
            f"Columns: {df.shape[1]:4}"
        )

    print("\nMISSING FILES:")

    if missing_files:
        for name, error in missing_files.items():
            print(f"{name}: {error}")
    else:
        print("None")

    print("\nFAILED FILES:")

    if failed_files:
        for name, error in failed_files.items():
            print(f"{name}: {error}")
    else:
        print("None")

    print("\nTOTAL DATASETS:")
    print(f"Expected: {len(DATA_FILES)}")
    print(f"Loaded:   {len(loaded_data)}")
    print(f"Missing:  {len(missing_files)}")
    print(f"Failed:   {len(failed_files)}")

    print("\nDATA LOADER TEST COMPLETED")

    return loaded_data


if __name__ == "__main__":
    print_data_report()
