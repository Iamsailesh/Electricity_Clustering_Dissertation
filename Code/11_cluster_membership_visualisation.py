
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

project_folder = (
    Path.home()
    / "Desktop"
    / "Electricity_Clustering_Dissertation"
)

results_file = (
    project_folder
    / "Results"
    / "borough_cluster_memberships.csv"
)

membership_df = pd.read_csv(results_file)

subset = membership_df[
    (membership_df["Representation"] == "Absolute")
    & (membership_df["Algorithm"] == "K-Means")
    & (membership_df["Number of Clusters"] == 3)
]

cluster_sizes = (
    subset.groupby("Cluster")
    .size()
    .sort_index()
)

plt.figure(figsize=(9, 6))

bars = plt.bar(
    cluster_sizes.index.astype(str),
    cluster_sizes.values
)

for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        str(int(height)),
        ha="center",
        va="bottom"
    )

plt.title("Cluster Sizes: K-Means on Absolute Consumption (k=3)")
plt.xlabel("Cluster")
plt.ylabel("Number of London Local Authorities")
plt.xticks(cluster_sizes.index.astype(str))
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

figure_file = (
    project_folder
    / "Results"
    / "kmeans_absolute_k3_cluster_sizes.png"
)

plt.savefig(figure_file, dpi=300, bbox_inches="tight")
plt.show()

print(f"Figure saved to: {figure_file}")
print("\nCluster sizes:")
print(cluster_sizes)
