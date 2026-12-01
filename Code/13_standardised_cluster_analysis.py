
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

subset = membership_df[
    (membership_df["Representation"] == "Standardised")
    & (membership_df["Algorithm"] == "K-Means")
    & (membership_df["Number of Clusters"] == 3)
]

print("\nBOROUGHS IN EACH STANDARDISED CLUSTER")

for cluster in sorted(subset["Cluster"].unique()):

    boroughs = subset.loc[
        subset["Cluster"] == cluster, "Borough"
    ].tolist()

    print(f"\nCluster {cluster} ({len(boroughs)} boroughs):")

    for borough in boroughs:
        print(f" - {borough}")

plt.figure(figsize=(14, 9))

for cluster in sorted(subset["Cluster"].unique()):

    boroughs = subset.loc[
        subset["Cluster"] == cluster, "Borough"
    ]

    plt.scatter(
        [cluster] * len(boroughs),
        boroughs,
        label=f"Cluster {cluster}",
        s=80
    )

plt.title(
    "London Borough Cluster Memberships "
    "(K-Means, Standardised Consumption, k=3)"
)

plt.xlabel("Cluster")
plt.ylabel("London Local Authority")
plt.legend(title="Cluster")
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()

figure_file = (
    project_folder
    / "Results"
    / "kmeans_standardised_k3_memberships.png"
)

plt.savefig(figure_file, dpi=300, bbox_inches="tight")
plt.show()

print(f"\nFigure saved to: {figure_file}")
