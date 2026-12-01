
from pathlib import Path
import pandas as pd

project_folder = Path.home() / "Desktop" / "Electricity_Clustering_Dissertation"
results_folder = project_folder / "Results"

metrics_file = results_folder / "clustering_metrics.csv"
metrics_df = pd.read_csv(metrics_file)
stability_file = results_folder / "temporal_stability_summary.csv"
stability_df = pd.read_csv(stability_file)

stability_df = stability_df.rename(
    columns={
        "mean": "Mean ARI",
        "min": "Minimum ARI",
        "max": "Maximum ARI"
    }
)

model_summary = pd.merge(
    metrics_df,
    stability_df,
    on=["Representation", "Algorithm", "Number of Clusters"],
    how="left"
)


def interpretability_note(row):
    sizes = [
        int(size.strip())
        for size in row["Cluster Sizes"].split(",")
    ]

    if 1 in sizes:
        return "Contains singleton cluster(s); interpret cautiously"
    elif min(sizes) <= 3:
        return "Contains very small cluster(s); interpret cautiously"
    else:
        return "No singleton clusters"

model_summary["Interpretability Note"] = model_summary.apply(
    interpretability_note,
    axis=1
)

model_summary = model_summary.sort_values(
    by=["Representation", "Algorithm", "Number of Clusters"]
)

output_file = results_folder / "model_selection_summary.csv"
model_summary.to_csv(output_file, index=False)

print("\nMODEL SELECTION SUMMARY\n")
print(model_summary.to_string(index=False))

print("\nSummary saved to:")
print(output_file)
