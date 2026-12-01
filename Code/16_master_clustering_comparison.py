
from pathlib import Path
import pandas as pd

project_folder = Path.home() / "Desktop" / "Electricity_Clustering_Dissertation"
results_folder = project_folder / "Results"

metrics_file = results_folder / "clustering_metrics.csv"
metrics_df = pd.read_csv(metrics_file)

comparison_table = metrics_df.sort_values(
    by=["Representation", "Algorithm", "Number of Clusters"]
)

print("\nMASTER CLUSTERING COMPARISON TABLE\n")
print(comparison_table.to_string(index=False))

output_file = results_folder / "master_clustering_comparison.csv"
comparison_table.to_csv(output_file, index=False)

print("\nMaster comparison table saved to:")
print(output_file)
