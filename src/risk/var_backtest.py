
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.special import xlogy
from scipy.stats import chi2


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BACKTEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "portfolio"
    / "backtest"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "risk"
    / "var_backtest"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 252

CONFIDENCE_LEVELS = [0.95, 0.99]


# ============================================================
# LOAD RETURNS
# ============================================================

def load_returns():

    file_path = BACKTEST_DIR / "daily_backtest_returns.csv"

    returns = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    ).sort_index()

    if returns.isna().any().any():
        raise ValueError("Missing returns detected.")

    return returns


# ============================================================
# KUPIEC PROPORTION OF FAILURES TEST
# ============================================================

def kupiec_test(exceptions, expected_exception_rate):

    exceptions = np.asarray(
        exceptions,
        dtype=int
    )

    observations = len(exceptions)

    failures = int(exceptions.sum())

    observed_rate = failures / observations

    # Likelihood under observed exception probability.
    log_likelihood_observed = (
        xlogy(failures, observed_rate)
        + xlogy(
            observations - failures,
            1 - observed_rate
        )
    )

    # Likelihood under the expected exception probability.
    log_likelihood_expected = (
        xlogy(
            failures,
            expected_exception_rate
        )
        + xlogy(
            observations - failures,
            1 - expected_exception_rate
        )
    )

    lr_statistic = -2 * (
        log_likelihood_expected
        - log_likelihood_observed
    )

    lr_statistic = max(float(lr_statistic), 0.0)

    p_value = chi2.sf(
        lr_statistic,
        df=1
    )

    return {
        "Observations": observations,
        "Exceptions": failures,
        "Expected_Exception_Rate": expected_exception_rate,
        "Observed_Exception_Rate": observed_rate,
        "Expected_Exception_Count": (
            observations * expected_exception_rate
        ),
        "Kupiec_LR_Statistic": lr_statistic,
        "Kupiec_P_Value": p_value,
        "Reject_Coverage_At_5_Percent": p_value < 0.05
    }


# ============================================================
# ROLLING HISTORICAL VAR
# ============================================================

def calculate_rolling_var(returns):

    records = []

    for strategy in returns.columns:

        series = returns[strategy].dropna()

        for confidence in CONFIDENCE_LEVELS:

            alpha = 1 - confidence

            # Shift by one day so the current return
            # never participates in its own VaR estimate.
            historical_quantile = (
                series
                .rolling(
                    window=LOOKBACK,
                    min_periods=LOOKBACK
                )
                .quantile(alpha)
                .shift(1)
            )

            valid = historical_quantile.notna()

            strategy_returns = series.loc[valid]

            quantiles = historical_quantile.loc[valid]

            exceptions = (
                strategy_returns < quantiles
            )

            for date in strategy_returns.index:

                records.append({
                    "Date": date,
                    "Strategy": strategy,
                    "Confidence_Level": confidence,
                    "Actual_Return": strategy_returns.loc[date],
                    "VaR_Loss_Threshold": -quantiles.loc[date],
                    "Exception": bool(exceptions.loc[date])
                })

    return pd.DataFrame(records)


# ============================================================
# SUMMARIZE EXCEPTIONS
# ============================================================

def summarize_var_backtest(rolling_var):

    results = []

    for (strategy, confidence), group in rolling_var.groupby(
        ["Strategy", "Confidence_Level"]
    ):

        expected_rate = 1 - confidence

        test_results = kupiec_test(
            group["Exception"].to_numpy(),
            expected_rate
        )

        test_results["Strategy"] = strategy

        test_results["Confidence_Level"] = confidence

        results.append(test_results)

    return pd.DataFrame(results)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nROLLING HISTORICAL VAR BACKTEST")
    print("=" * 70)

    returns = load_returns()

    print("\nInput observations:", len(returns))
    print("Rolling lookback:", LOOKBACK)
    print("Confidence levels:", CONFIDENCE_LEVELS)

    rolling_var = calculate_rolling_var(returns)

    if rolling_var.empty:
        raise ValueError(
            "No rolling VaR observations generated."
        )

    summary = summarize_var_backtest(
        rolling_var
    )

    exceptions_only = rolling_var[
        rolling_var["Exception"]
    ].copy()

    # Save results.
    rolling_var.to_csv(
        OUTPUT_DIR / "rolling_var_predictions.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "var_backtest_summary.csv",
        index=False
    )

    exceptions_only.to_csv(
        OUTPUT_DIR / "var_exceptions.csv",
        index=False
    )

    # Display results.
    print("\nROLLING VAR BACKTEST SUMMARY:")
    print(
        summary.round(5).to_string(index=False)
    )

    print("\nTOTAL ROLLING VAR OBSERVATIONS:")
    print(len(rolling_var))

    print("\nTOTAL VAR EXCEPTIONS:")
    print(len(exceptions_only))

    print("\nKUPIEC TEST INTERPRETATION:")
    print(
        "Reject = observed exception frequency is "
        "statistically inconsistent with the expected "
        "frequency at the 5% significance level."
    )

    print("\nOUTPUT FILES:")
    print("- rolling_var_predictions.csv")
    print("- var_backtest_summary.csv")
    print("- var_exceptions.csv")

    print("\nROLLING VAR BACKTEST COMPLETED")


if __name__ == "__main__":
    main()
