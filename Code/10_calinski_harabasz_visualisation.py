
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
    / "clustering_metrics.csv"
)

metrics_df = pd.read_csv(results_file)

configurations = metrics_df[
    ["Representation", "Algorithm"]
].drop_duplicates()

plt.figure(figsize=(10, 6))

for _, config in configurations.iterrows():

    representation = config["Representation"]
    algorithm = config["Algorithm"]

    subset = metrics_df[
        (metrics_df["Representation"] == representation)
        & (metrics_df["Algorithm"] == algorithm)
    ]

    plt.plot(
        subset["Number of Clusters"],
        subset["Calinski-Harabasz Score"],
        marker="o",
        label=f"{algorithm} - {representation}"
    )

plt.title("Calinski-Harabasz Score Comparison Across Clustering Configurations")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Calinski-Harabasz Score (Higher is Better)")
plt.xticks([2, 3, 4, 5, 6])
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

figure_file = (
    project_folder
    / "Results"
    / "calinski_harabasz_comparison.png"
)

plt.savefig(figure_file, dpi=300, bbox_inches="tight")
plt.show()

print(f"Figure saved to: {figure_file}")
