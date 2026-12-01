
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

project_folder = Path.home() / "Desktop" / "Electricity_Clustering_Dissertation"
results_folder = project_folder / "Results"

data_file = results_folder / "temporal_stability_summary.csv"
stability_df = pd.read_csv(data_file)
print("Column names:")
print(stability_df.columns.tolist())

print(stability_df.head())

plt.figure(figsize=(12, 7))

for (representation, algorithm), group in stability_df.groupby(
    ["Representation", "Algorithm"]
):
    group = group.sort_values("Number of Clusters")

    plt.plot(
        group["Number of Clusters"],
        group["mean"],
        marker="o",
        label=f"{representation} - {algorithm}"
    )

plt.axhline(y=0, linestyle="--", linewidth=1)

plt.title("Temporal Stability of Borough Clusters Across Overlapping Windows")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Mean Adjusted Rand Index (ARI)")
plt.xticks([2, 3, 4, 5, 6])
plt.legend(title="Representation - Algorithm")
plt.grid(True, alpha=0.3)
plt.tight_layout()

output_file = results_folder / "temporal_stability_ARI_comparison.png"
plt.savefig(output_file, dpi=300, bbox_inches="tight")

plt.show()

print("Temporal stability plot saved to:")
print(output_file)
