
from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score
)

project_folder = (
    Path.home()
    / "Desktop"
    / "Electricity_Clustering_Dissertation"
)

absolute_file = (
    project_folder
    / "Data"
    / "Processed"
    / "borough_year_absolute.csv"
)

absolute_df = pd.read_csv(
    absolute_file,
    index_col=0
)

absolute_without_city = absolute_df.drop(
    index="City of London"
)

print("Original data shape:", absolute_df.shape)
print("Data shape excluding City of London:",
      absolute_without_city.shape)

print("\nCity of London excluded successfully.")

sensitivity_results = []

X = absolute_without_city.values

for algorithm in ["K-Means", "Agglomerative"]:

    for k in range(2, 7):

        if algorithm == "K-Means":
            model = KMeans(
                n_clusters=k,
                random_state=42,
                n_init=10
            )
        else:
            model = AgglomerativeClustering(
                n_clusters=k,
                linkage="ward"
            )

        labels = model.fit_predict(X)

        silhouette = silhouette_score(X, labels)
        davies_bouldin = davies_bouldin_score(X, labels)
        calinski_harabasz = calinski_harabasz_score(X, labels)

        cluster_sizes = pd.Series(labels).value_counts().sort_index()

        sensitivity_results.append({
            "Algorithm": algorithm,
            "Number of Clusters": k,
            "Silhouette Score": silhouette,
            "Davies-Bouldin Index": davies_bouldin,
            "Calinski-Harabasz Score": calinski_harabasz,
            "Cluster Sizes": cluster_sizes.to_dict()
        })

        print(f"\nAlgorithm: {algorithm}, k={k}")
        print("Cluster sizes:", cluster_sizes.to_dict())

sensitivity_df = pd.DataFrame(sensitivity_results)

print("\nSensitivity Analysis Results:")
print(sensitivity_df.to_string(index=False))

sensitivity_file = (
    project_folder
    / "Results"
    / "sensitivity_analysis_without_city.csv"
)

sensitivity_df.to_csv(sensitivity_file, index=False)

print(f"\nSensitivity analysis results saved to: {sensitivity_file}")
