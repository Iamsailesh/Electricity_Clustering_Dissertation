
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

project_folder = (
    Path.home()
    / "Desktop"
    / "Electricity_Clustering_Dissertation"
)

membership_file = (
    project_folder
    / "Results"
    / "borough_cluster_memberships.csv"
)

membership_df = pd.read_csv(membership_file)

# Select K-Means, Absolute, k = 3
subset = membership_df[
    (membership_df["Representation"] == "Absolute")
    & (membership_df["Algorithm"] == "K-Means")
    & (membership_df["Number of Clusters"] == 3)
]

print("\nBOROUGHS IN EACH CLUSTER")
for cluster in sorted(subset["Cluster"].unique()):

    boroughs = subset.loc[
        subset["Cluster"] == cluster, "Borough"
    ].tolist()

    print(f"\nCluster {cluster} ({len(boroughs)} boroughs):")
    for borough in boroughs:
        print(f" - {borough}")

data_file = (
    project_folder
    / "Data"
    / "Processed"
    / "borough_year_absolute.csv"
)

absolute_df = pd.read_csv(data_file, index_col=0)

cluster_labels = subset.set_index("Borough")["Cluster"]

absolute_df["Cluster"] = cluster_labels

cluster_profiles = absolute_df.groupby("Cluster").mean()

print("\nAVERAGE CONSUMPTION BY CLUSTER AND YEAR")
print(cluster_profiles.round(2))

plt.figure(figsize=(12, 6))

for cluster in cluster_profiles.index:

    plt.plot(
        cluster_profiles.columns,
        cluster_profiles.loc[cluster],
        marker="o",
        label=f"Cluster {cluster}"
    )

plt.title(
    "Average Domestic Electricity Consumption "
    "Profiles by Cluster (K-Means, Absolute, k=3)"
)
plt.xlabel("Year")
plt.ylabel("Mean Consumption (kWh per Household)")
plt.legend(title="Cluster")
plt.grid(True, alpha=0.3)

plt.tight_layout()

figure_file = (
    project_folder
    / "Results"
    / "kmeans_absolute_k3_cluster_profiles.png"
)

plt.savefig(figure_file, dpi=300, bbox_inches="tight")
plt.show()

print(f"\nFigure saved to: {figure_file}")
