"""Part 3: Segment customers with K-Means clustering."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# Data source: Mall Customers dataset,
# https://github.com/tanishq21/Mall-Customers/blob/main/Mall_Customers.csv
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "customer_segments.csv"
OUTPUT_DIR = ROOT / "outputs"
NUMERICAL_FEATURES = ["annual_spending", "purchase_frequency", "age"]


def strategy_for_cluster(row: pd.Series, overall: pd.Series) -> str:
    high_spending = row["annual_spending"] >= overall["annual_spending"]
    high_frequency = row["purchase_frequency"] >= overall["purchase_frequency"]
    if high_spending and high_frequency:
        return "VIP rewards, early access, and exclusive high-value promotions"
    if not high_spending and not high_frequency:
        return "Welcome offers, reminders, and low-cost re-engagement campaigns"
    return "Personalized bundles, loyalty points, and recommendations to increase frequency"


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    missing = set(NUMERICAL_FEATURES).difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(data[NUMERICAL_FEATURES])

    k_values = range(1, 9)
    inertias = []
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
        kmeans.fit(scaled_features)
        inertias.append(kmeans.inertia_)

    plt.figure(figsize=(8, 5))
    plt.plot(list(k_values), inertias, marker="o", linewidth=2)
    plt.axvline(3, color="darkorange", linestyle="--", label="Selected K = 3")
    plt.title("Elbow Method for Customer Segmentation")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia")
    plt.xticks(list(k_values))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "elbow_plot.png", dpi=160)
    plt.close()

    # The largest bend in the elbow plot is around K=3, so three segments are
    # selected: a useful balance between detail and interpretability.
    selected_k = 3
    model = KMeans(n_clusters=selected_k, random_state=42, n_init=20)
    data["cluster"] = model.fit_predict(scaled_features)

    summary = data.groupby("cluster")[NUMERICAL_FEATURES].mean().round(2)
    summary.insert(0, "customer_count", data["cluster"].value_counts().sort_index())
    overall = data[NUMERICAL_FEATURES].mean()
    summary["marketing_strategy"] = summary.apply(
        lambda row: strategy_for_cluster(row, overall), axis=1
    )
    summary.to_csv(OUTPUT_DIR / "cluster_summary.csv")
    data.to_csv(OUTPUT_DIR / "customer_segments_with_clusters.csv", index=False)

    plt.figure(figsize=(8, 5))
    for cluster in sorted(data["cluster"].unique()):
        subset = data[data["cluster"] == cluster]
        plt.scatter(
            subset["annual_spending"],
            subset["purchase_frequency"],
            label=f"Cluster {cluster}",
            alpha=0.75,
        )
    plt.title("Customer Segments by Spending and Purchase Frequency")
    plt.xlabel("Estimated annual spending ($)")
    plt.ylabel("Purchases per year")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "customer_segments_scatter.png", dpi=160)
    plt.close()

    print("CUSTOMER SEGMENTATION")
    print(f"Records used: {len(data)}")
    print(f"Selected K: {selected_k} (the elbow is approximately at K=3)")
    print("Inertia values:")
    for k, inertia in zip(k_values, inertias):
        print(f"  K={k}: {inertia:.2f}")
    print("\nCluster summary:")
    print(summary.to_string())
    print("\nSaved: outputs/elbow_plot.png")
    print("Saved: outputs/customer_segments_scatter.png")
    print("Saved: outputs/cluster_summary.csv")
    print("Saved: outputs/customer_segments_with_clusters.csv")


if __name__ == "__main__":
    main()
