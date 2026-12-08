
import pandas as pd
import yaml

from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

RETURNS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "daily_returns.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "portfolio"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD CONFIGURATION
# ============================================================

def load_config():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# ============================================================
# DEFINE PORTFOLIO UNIVERSE
# ============================================================

def get_asset_universe(config):

    assets = config["assets"]

    asset_groups = {
        "US_Stock": assets["us_stocks"],
        "International_Stock": assets["international_stocks"],
        "Equity_ETF": assets["equity_etfs"],
        "Gold_ETF": assets["gold_etfs"]
    }

    records = []

    for asset_type, tickers in asset_groups.items():

        for ticker in tickers:

            records.append({
                "Asset": ticker,
                "Asset_Type": asset_type
            })

    return pd.DataFrame(records)


# ============================================================
# LOAD DAILY RETURNS
# ============================================================

def load_returns():

    if not RETURNS_PATH.exists():
        raise FileNotFoundError(
            f"Daily returns file not found: {RETURNS_PATH}"
        )

    returns = pd.read_csv(
        RETURNS_PATH,
        index_col=0,
        parse_dates=True
    )

    returns.index.name = "Date"

    returns = returns.sort_index()

    return returns


# ============================================================
# PREPARE PORTFOLIO DATA
# ============================================================

def prepare_portfolio_data(returns, universe):

    selected_assets = universe["Asset"].tolist()

    missing_assets = [
        asset for asset in selected_assets
        if asset not in returns.columns
    ]

    if missing_assets:
        raise ValueError(
            f"Assets missing from daily returns: {missing_assets}"
        )

    portfolio_returns = returns[selected_assets].copy()

    # Remove the initial row created by percentage-change calculation.
    portfolio_returns = portfolio_returns.dropna(how="all")

    # Do not silently fill missing asset returns.
    missing_counts = portfolio_returns.isna().sum()

    if missing_counts.any():
        raise ValueError(
            "Missing daily returns detected:\n"
            + missing_counts[missing_counts > 0].to_string()
        )

    if not portfolio_returns.index.is_monotonic_increasing:
        raise ValueError("Dates are not in chronological order.")

    if portfolio_returns.index.has_duplicates:
        raise ValueError("Duplicate dates detected.")

    if not portfolio_returns.apply(
        lambda column: column.map(lambda value: pd.notna(value) and abs(value) < float("inf")).all()
    ).all():
        raise ValueError("Infinite or invalid return values detected.")

    return portfolio_returns


# ============================================================
# GENERATE SUMMARY
# ============================================================

def generate_asset_summary(returns, universe):

    summary = []

    for asset in returns.columns:

        daily_returns = returns[asset]

        annualized_return = (
            (1 + daily_returns).prod()
            ** (252 / len(daily_returns))
            - 1
        )

        annualized_volatility = (
            daily_returns.std() * (252 ** 0.5)
        )

        summary.append({
            "Asset": asset,
            "Annualized_Return": annualized_return,
            "Annualized_Volatility": annualized_volatility,
            "Daily_Mean_Return": daily_returns.mean(),
            "Daily_Std_Return": daily_returns.std()
        })

    summary = pd.DataFrame(summary)

    summary = summary.merge(
        universe,
        on="Asset",
        how="left",
        validate="one_to_one"
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nPORTFOLIO DATA PREPARATION")
    print("=" * 65)

    config = load_config()

    universe = get_asset_universe(config)

    returns = load_returns()

    portfolio_returns = prepare_portfolio_data(
        returns,
        universe
    )

    summary = generate_asset_summary(
        portfolio_returns,
        universe
    )

    # Save portfolio dataset.
    portfolio_returns.to_csv(
        OUTPUT_DIR / "portfolio_returns.csv"
    )

    universe.to_csv(
        OUTPUT_DIR / "portfolio_asset_universe.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "portfolio_asset_summary.csv",
        index=False
    )

    # Report default portfolio from configuration.
    default_assets = config["portfolio"]["default_assets"]

    print("\nPORTFOLIO UNIVERSE:")
    print(universe.to_string(index=False))

    print("\nDEFAULT PORTFOLIO:")
    print(default_assets)

    print("\nPORTFOLIO RETURNS SHAPE:")
    print(portfolio_returns.shape)

    print("\nDATE RANGE:")
    print(portfolio_returns.index.min())
    print("to")
    print(portfolio_returns.index.max())

    print("\nMISSING VALUES:")
    print(portfolio_returns.isna().sum().sum())

    print("\nASSET SUMMARY:")
    print(summary.round(4).to_string(index=False))

    print("\nSAVED FILES:")
    print("- portfolio_returns.csv")
    print("- portfolio_asset_universe.csv")
    print("- portfolio_asset_summary.csv")

    print("\nPORTFOLIO DATA PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
