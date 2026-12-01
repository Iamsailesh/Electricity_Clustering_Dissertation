
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage

project_folder = (
    Path.home()
    / "Desktop"
    / "Electricity_Clustering_Dissertation"
)

data_file = (
    project_folder
    / "Data"
    / "Processed"
    / "borough_year_absolute.csv"
)

absolute_df = pd.read_csv(
    data_file,
    index_col=0
)

X = absolute_df.values
Z = linkage(X, method="ward")

plt.figure(figsize=(16, 8))

dendrogram(
    Z,
    labels=absolute_df.index,
    leaf_rotation=90,
    leaf_font_size=8
)

plt.title(
    "Hierarchical Clustering Dendrogram "
    "of London Boroughs (Absolute Consumption, 2007–2024)"
)
plt.xlabel("London Local Authority")
plt.ylabel("Ward Linkage Distance")

plt.tight_layout()


figure_file = (
    project_folder
    / "Results"
    / "absolute_consumption_dendrogram.png"
)

plt.savefig(figure_file, dpi=300, bbox_inches="tight")
plt.show()

print(f"Dendrogram saved to: {figure_file}")
