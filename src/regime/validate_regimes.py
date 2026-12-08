
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "features" / "model_ready"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "regime"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_CLUSTERS = [2, 3]
RANDOM_STATE = 42


def load_datasets():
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

    test_original = pd.read_csv(
        MODEL_DIR / "test_original.csv",
        parse_dates=["Date"],
        index_col="Date"
    )

    return train, test, test_original


def calculate_episode_statistics(labels):
    episode_id = labels.ne(labels.shift()).cumsum()

    episodes = pd.DataFrame({
        "Cluster": labels,
        "Episode": episode_id
    })

    lengths = (
        episodes.groupby(["Cluster", "Episode"])
        .size()
        .rename("Duration")
        .reset_index()
    )

    return (
        lengths.groupby("Cluster")["Duration"]
        .agg(
            Number_of_Episodes="count",
            Average_Duration="mean",
            Median_Duration="median",
            Maximum_Duration="max"
        )
    )


def validate_model(train, test, test_original, k):
    print("\n" + "=" * 65)
    print(f"OUT-OF-SAMPLE VALIDATION: K = {k}")
    print("=" * 65)

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=20,
        max_iter=500
    )

    # Fit exclusively on training data.
    model.fit(train)

    # Predict unseen test observations.
    predictions = model.predict(test)

    labels = pd.Series(
        predictions,
        index=test.index,
        name="Cluster"
    )

    # Test-period cluster distribution.
    distribution = (
        labels.value_counts()
        .sort_index()
        .rename("Observations")
        .to_frame()
    )

    distribution["Percentage"] = (
        distribution["Observations"] / len(labels) * 100
    )

    print("\nTEST CLUSTER DISTRIBUTION:")
    print(distribution.round(2).to_string())

    # Economic interpretation using unscaled test features.
    test_profiles = test_original.copy()
    test_profiles["Cluster"] = labels

    centroids = test_profiles.groupby("Cluster").mean()

    print("\nTEST CLUSTER CENTROIDS (ORIGINAL UNITS):")
    print(centroids.round(4).to_string())

    # Test silhouette score.
    number_of_labels = labels.nunique()

    if 2 <= number_of_labels < len(labels):
        score = silhouette_score(test, labels)
        print("\nTest silhouette score:", round(score, 4))
    else:
        score = np.nan
        print("\nTest silhouette unavailable.")

    # Regime switching statistics.
    switches = int(labels.ne(labels.shift()).sum() - 1)

    switch_rate = switches / (len(labels) - 1) * 100

    print("\nREGIME SWITCHING:")
    print("Number of switches:", switches)
    print("Switch rate (%):", round(switch_rate, 2))

    episodes = calculate_episode_statistics(labels)

    print("\nTEST EPISODE STATISTICS:")
    print(episodes.round(2).to_string())

    # Save test results.
    labels.to_frame().to_csv(
        OUTPUT_DIR / f"test_regime_labels_k{k}.csv",
        index_label="Date"
    )

    distribution.to_csv(
        OUTPUT_DIR / f"test_distribution_k{k}.csv"
    )

    centroids.to_csv(
        OUTPUT_DIR / f"test_centroids_k{k}.csv"
    )

    episodes.to_csv(
        OUTPUT_DIR / f"test_episodes_k{k}.csv"
    )

    # Save fitted model for later comparison.
    import joblib

    joblib.dump(
        model,
        OUTPUT_DIR / f"kmeans_k{k}.pkl"
    )

    return {
        "Clusters": k,
        "Test_Silhouette": score,
        "Test_Switches": switches,
        "Test_Switch_Rate_%": switch_rate,
        "Clusters_Present": number_of_labels
    }


def main():
    print("\nSTARTING OUT-OF-SAMPLE REGIME VALIDATION")
    print("=" * 65)

    train, test, test_original = load_datasets()

    print("Training observations:", len(train))
    print("Testing observations:", len(test))
    print("Test period:", test.index.min(), "to", test.index.max())

    results = []

    for k in CANDIDATE_CLUSTERS:
        result = validate_model(
            train,
            test,
            test_original,
            k
        )

        results.append(result)

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT_DIR / "out_of_sample_comparison.csv",
        index=False
    )

    print("\nFINAL OUT-OF-SAMPLE COMPARISON")
    print("=" * 65)
    print(summary.round(4).to_string(index=False))

    print("\nValidation files saved in:", OUTPUT_DIR)
    print("\nOUT-OF-SAMPLE VALIDATION COMPLETED")


if __name__ == "__main__":
    main()
