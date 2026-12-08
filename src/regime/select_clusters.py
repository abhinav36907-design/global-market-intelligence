
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "features" / "model_ready" / "train_scaled.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "regime"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CLUSTER_COUNTS = [2, 3, 4, 5, 6]


def load_training_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {INPUT_FILE}"
        )

    data = pd.read_csv(
        INPUT_FILE,
        parse_dates=["Date"],
        index_col="Date"
    )

    if data.isna().any().any():
        raise ValueError("Missing values found in training data.")

    return data


def evaluate_clusters(data):
    results = []
    fitted_models = {}

    print("\nK-MEANS CLUSTER EVALUATION")
    print("=" * 65)

    for k in CLUSTER_COUNTS:
        print(f"\nEvaluating {k} clusters...")

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20,
            max_iter=500
        )

        labels = model.fit_predict(data)

        score = silhouette_score(data, labels)

        cluster_sizes = pd.Series(labels).value_counts().sort_index()

        results.append({
            "Clusters": k,
            "Inertia": model.inertia_,
            "Silhouette_Score": score,
            "Smallest_Cluster": cluster_sizes.min(),
            "Largest_Cluster": cluster_sizes.max()
        })

        fitted_models[k] = model

        print("Inertia:", round(model.inertia_, 3))
        print("Silhouette score:", round(score, 4))
        print("Cluster sizes:", cluster_sizes.to_dict())

    return pd.DataFrame(results), fitted_models


def plot_elbow(results):
    plt.figure(figsize=(9, 5))

    plt.plot(
        results["Clusters"],
        results["Inertia"],
        marker="o"
    )

    plt.title("K-Means Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.xticks(CLUSTER_COUNTS)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "elbow_method.png",
        dpi=300
    )

    plt.close()


def plot_silhouette(results):
    plt.figure(figsize=(9, 5))

    plt.plot(
        results["Clusters"],
        results["Silhouette_Score"],
        marker="o"
    )

    plt.title("Silhouette Score by Cluster Count")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.xticks(CLUSTER_COUNTS)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "silhouette_scores.png",
        dpi=300
    )

    plt.close()


def main():
    print("\nSTARTING K-MEANS CLUSTER SELECTION")
    print("=" * 65)

    data = load_training_data()

    print("Training observations:", len(data))
    print("Features:", len(data.columns))

    results, models = evaluate_clusters(data)

    results.to_csv(
        OUTPUT_DIR / "cluster_evaluation.csv",
        index=False
    )

    plot_elbow(results)
    plot_silhouette(results)

    print("\nFINAL CLUSTER EVALUATION")
    print("=" * 65)
    print(results.round(4).to_string(index=False))

    print("\nHighest silhouette score:")
    best_row = results.loc[
        results["Silhouette_Score"].idxmax()
    ]
    print(best_row.to_string())

    print("\nSaved files:")
    print("- cluster_evaluation.csv")
    print("- elbow_method.png")
    print("- silhouette_scores.png")

    print("\nCLUSTER SELECTION COMPLETED")


if __name__ == "__main__":
    main()
