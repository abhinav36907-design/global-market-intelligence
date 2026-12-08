
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import KMeans


# ============================================================
# PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = DATA_DIR / "features" / "model_ready"
REGIME_DIR = DATA_DIR / "regime"

REGIME_DIR.mkdir(parents=True, exist_ok=True)

N_CLUSTERS = 2
RANDOM_STATE = 42


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    train = pd.read_csv(
        MODEL_DIR / "train_scaled.csv",
        parse_dates=["Date"],
        index_col="Date"
    )

    test = pd.read_csv(
        MODEL_DIR / "test_scaled.csv",
        parse_dates=["Date"],
        index_col="Date"
    )

    original_features = pd.read_csv(
        DATA_DIR / "features" / "market_regime_features.csv",
        parse_dates=["Date"],
        index_col="Date"
    )

    prices = pd.read_csv(
        DATA_DIR / "global_market_prices.csv",
        parse_dates=["Date"],
        index_col="Date"
    )

    # Load the scaler fitted exclusively on training data
    scaler = joblib.load(
        MODEL_DIR / "regime_scaler.pkl"
    )

    return train, test, original_features, prices, scaler


# ============================================================
# TRAIN MODEL AND PREDICT REGIMES
# ============================================================

def train_and_predict(train, test):

    model = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=20,
        max_iter=500
    )

    train_labels = pd.Series(
        model.fit_predict(train),
        index=train.index,
        name="Cluster_ID"
    )

    test_labels = pd.Series(
        model.predict(test),
        index=test.index,
        name="Cluster_ID"
    )

    return model, train_labels, test_labels


# ============================================================
# INTERPRET CLUSTERS
# ============================================================

def create_regime_mapping(model, feature_columns):

    centroids = pd.DataFrame(
        model.cluster_centers_,
        columns=feature_columns
    )

    bearish_cluster = int(
        centroids["spy_momentum_63d"].idxmin()
    )

    bullish_cluster = int(
        centroids["spy_momentum_63d"].idxmax()
    )

    mapping = {
        bearish_cluster: "Bearish / High-risk",
        bullish_cluster: "Bullish / Lower-risk"
    }

    return mapping, centroids


# ============================================================
# CREATE FULL-HISTORY REGIME ASSIGNMENTS
# ============================================================

def create_assignments(
    train_labels,
    test_labels,
    original_features,
    prices,
    mapping
):

    labels = pd.concat(
        [train_labels, test_labels]
    ).sort_index()

    assignments = labels.to_frame()

    assignments["Regime"] = (
        assignments["Cluster_ID"].map(mapping)
    )

    # Attach original, unscaled features for interpretation
    selected_features = original_features.loc[
        assignments.index
    ]

    assignments = assignments.join(
        selected_features,
        how="left"
    )

    assignments["SPY_Close"] = prices.loc[
        assignments.index, "SPY"
    ]

    return assignments


# ============================================================
# REGIME TRANSITION MATRIX
# ============================================================

def create_transition_matrix(assignments):

    transitions = pd.crosstab(
        assignments["Regime"].shift(1),
        assignments["Regime"],
        normalize="index"
    )

    transitions.to_csv(
        REGIME_DIR / "regime_transition_matrix.csv"
    )

    return transitions


# ============================================================
# REGIME SUMMARY
# ============================================================

def create_regime_summary(assignments):

    summary = assignments.groupby("Regime").agg(
        Observations=("Cluster_ID", "count"),
        Average_21d_Momentum=("spy_momentum_21d", "mean"),
        Average_63d_Momentum=("spy_momentum_63d", "mean"),
        Average_21d_Volatility=("spy_volatility_21d", "mean"),
        Average_63d_Volatility=("spy_volatility_63d", "mean"),
        Average_Equity_Breadth=("equity_breadth_21d", "mean"),
        Average_Drawdown=("spy_drawdown_252d", "mean")
    )

    summary["Percentage"] = (
        summary["Observations"] / len(assignments) * 100
    )

    summary.to_csv(
        REGIME_DIR / "final_regime_summary.csv"
    )

    return summary


# ============================================================
# VISUALIZE MARKET REGIMES
# ============================================================

def plot_regimes(assignments):

    plt.figure(figsize=(16, 7))

    for regime, group in assignments.groupby("Regime"):

        plt.scatter(
            group.index,
            group["SPY_Close"],
            label=regime,
            s=9
        )

    plt.title(
        "SPY Price History with Detected Market Regimes"
    )

    plt.xlabel("Date")
    plt.ylabel("SPY Adjusted Close")

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        REGIME_DIR / "market_regime_timeline.png",
        dpi=300
    )

    plt.close()


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\nFINALIZING MARKET REGIME MODEL")
    print("=" * 65)

    # Step 1: Load data and fitted scaler
    (
        train,
        test,
        original_features,
        prices,
        scaler
    ) = load_data()

    print("\nData loaded successfully.")

    # Step 2: Train K-Means and predict test labels
    model, train_labels, test_labels = train_and_predict(
        train,
        test
    )

    # Step 3: Interpret clusters
    mapping, centroids = create_regime_mapping(
        model,
        train.columns
    )

    # Step 4: Create full-history assignments
    assignments = create_assignments(
        train_labels,
        test_labels,
        original_features,
        prices,
        mapping
    )

    # Step 5: Save all regime assignments
    assignments.to_csv(
        REGIME_DIR / "all_market_regime_labels.csv",
        index_label="Date"
    )

    # Step 6: Save complete model artifact
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "regime_mapping": mapping,
            "feature_columns": list(train.columns),
            "n_clusters": N_CLUSTERS,
            "random_state": RANDOM_STATE
        },
        REGIME_DIR / "final_regime_model.pkl"
    )

    # Step 7: Save centroids
    centroids.to_csv(
        REGIME_DIR / "final_model_centroids_scaled.csv"
    )

    # Step 8: Generate transition matrix
    transitions = create_transition_matrix(
        assignments
    )

    # Step 9: Generate regime summary
    summary = create_regime_summary(
        assignments
    )

    # Step 10: Generate visualization
    plot_regimes(assignments)

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    print("\nREGIME MAPPING:")
    print(mapping)

    print("\nTRAINING CENTROIDS (SCALED):")
    print(centroids.round(3).to_string())

    print("\nFULL HISTORY REGIME SUMMARY:")
    print(summary.round(4).to_string())

    print("\nREGIME TRANSITION MATRIX:")
    print(transitions.round(3).to_string())

    print("\nMODEL OUTPUTS:")
    print("- final_regime_model.pkl (model + scaler + metadata)")
    print("- all_market_regime_labels.csv")
    print("- final_model_centroids_scaled.csv")
    print("- final_regime_summary.csv")
    print("- regime_transition_matrix.csv")
    print("- market_regime_timeline.png")

    print("\nFINAL REGIME MODEL COMPLETED")


if __name__ == "__main__":
    main()
