
import pandas as pd
import joblib

from pathlib import Path
from sklearn.cluster import KMeans

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "features" / "model_ready"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "regime"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CANDIDATE_CLUSTERS = [2, 3]


def load_data():
    train = pd.read_csv(
        MODEL_DIR / "train_scaled.csv",
        parse_dates=["Date"],
        index_col="Date"
    )

    scaler = joblib.load(MODEL_DIR / "regime_scaler.pkl")

    return train, scaler


def calculate_episode_statistics(labels):
    label_series = pd.Series(
        labels,
        index=labels.index,
        name="Cluster"
    )

    # Identify consecutive episodes of the same cluster.
    episode_id = label_series.ne(
        label_series.shift()
    ).cumsum()

    episodes = pd.DataFrame({
        "Cluster": label_series,
        "Episode": episode_id
    })

    episode_lengths = (
        episodes.groupby(["Cluster", "Episode"])
        .size()
        .rename("Duration")
        .reset_index()
    )

    return (
        episode_lengths.groupby("Cluster")["Duration"]
        .agg(
            Number_of_Episodes="count",
            Average_Duration="mean",
            Median_Duration="median",
            Maximum_Duration="max"
        )
    )


def profile_model(data, scaler, k):
    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=20,
        max_iter=500
    )

    labels = model.fit_predict(data)

    label_series = pd.Series(
        labels,
        index=data.index,
        name="Cluster"
    )

    # Convert standardized centroids back into original units.
    original_centroids = scaler.inverse_transform(
        model.cluster_centers_
    )

    centroids = pd.DataFrame(
        original_centroids,
        columns=data.columns
    )

    centroids.index.name = "Cluster"

    # Cluster sizes and percentages.
    distribution = (
        label_series.value_counts()
        .sort_index()
        .rename("Observations")
        .to_frame()
    )

    distribution["Percentage"] = (
        distribution["Observations"]
        / len(label_series) * 100
    )

    # Date ranges for each cluster.
    date_ranges = []

    for cluster in range(k):
        dates = label_series[label_series == cluster].index

        date_ranges.append({
            "Cluster": cluster,
            "First_Date": dates.min().date(),
            "Last_Date": dates.max().date()
        })

    date_ranges = pd.DataFrame(date_ranges).set_index("Cluster")

    episodes = calculate_episode_statistics(label_series)

    print(f"\n{'=' * 65}")
    print(f"CLUSTER PROFILE: K = {k}")
    print("=" * 65)

    print("\nCLUSTER DISTRIBUTION:")
    print(distribution.round(2).to_string())

    print("\nCLUSTER CENTROIDS (ORIGINAL UNITS):")
    print(centroids.round(4).to_string())

    print("\nCLUSTER DATE RANGES:")
    print(date_ranges.to_string())

    print("\nCLUSTER EPISODE STATISTICS (TRADING DAYS):")
    print(episodes.round(2).to_string())

    # Save outputs.
    centroids.to_csv(
        OUTPUT_DIR / f"cluster_centroids_k{k}.csv"
    )

    distribution.to_csv(
        OUTPUT_DIR / f"cluster_distribution_k{k}.csv"
    )

    episodes.to_csv(
        OUTPUT_DIR / f"cluster_episodes_k{k}.csv"
    )

    label_series.to_frame().to_csv(
    OUTPUT_DIR / f"training_labels_k{k}.csv",
    index_label="Date"
)

    date_ranges.to_csv(
        OUTPUT_DIR / f"cluster_date_ranges_k{k}.csv"
    )


def main():
    print("\nSTARTING CLUSTER INTERPRETATION")
    print("=" * 65)

    data, scaler = load_data()

    for k in CANDIDATE_CLUSTERS:
        profile_model(data, scaler, k)

    print("\nCLUSTER PROFILING COMPLETED")


if __name__ == "__main__":
    main()
