
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

project_folder = Path.home() / "Desktop" / "Electricity_Clustering_Dissertation"
data_folder = project_folder / "Data" / "Processed"
results_folder = project_folder / "Results"

data_file = data_folder / "borough_year_standardised.csv"
standardised_df = pd.read_csv(data_file, index_col=0)

membership_file = results_folder / "borough_cluster_memberships.csv"
membership_df = pd.read_csv(membership_file)

selected_memberships = membership_df[
    (membership_df["Representation"] == "Standardised") &
    (membership_df["Algorithm"] == "K-Means") &
    (membership_df["Number of Clusters"] == 3)
]

cluster_labels = selected_memberships.set_index("Borough")["Cluster"]

profile_data = standardised_df.copy()
profile_data["Cluster"] = cluster_labels

cluster_profiles = profile_data.groupby("Cluster").mean()

plt.figure(figsize=(12, 7))

for cluster in cluster_profiles.index:
    plt.plot(
        cluster_profiles.columns,
        cluster_profiles.loc[cluster],
        marker="o",
        label=f"Cluster {cluster}"
    )

plt.axhline(y=0, linestyle="--", linewidth=1)

plt.title(
    "Standardised Domestic Electricity Consumption "
    "Cluster Profiles (K-Means, k=3)"
)
plt.xlabel("Year")
plt.ylabel("Mean Standardised Consumption (z-score)")
plt.legend(title="Cluster")
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()

output_file = results_folder / "kmeans_standardised_k3_cluster_profiles.png"
plt.savefig(output_file, dpi=300, bbox_inches="tight")

plt.show()

print("Standardised cluster profile plot saved to:")
print(output_file)
