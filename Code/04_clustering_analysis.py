
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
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

standardised_file = (
    project_folder
    / "Data"
    / "Processed"
    / "borough_year_standardised.csv"
)


absolute_df = pd.read_csv(absolute_file, index_col=0)

standardised_df = pd.read_csv(
    standardised_file,
    index_col=0
)


print("ABSOLUTE CONSUMPTION DATA")
print("-" * 40)
print("Shape:", absolute_df.shape)
print(absolute_df.head())


print("\nSTANDARDISED CONSUMPTION DATA")
print("-" * 40)
print("Shape:", standardised_df.shape)
print(standardised_df.head())


X_absolute = absolute_df.values

X_standardised = standardised_df.values


clustering_results = []

membership_results = []


print("\nK-MEANS CLUSTERING: ABSOLUTE CONSUMPTION")
print("-" * 60)


for k in range(2, 7):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_absolute)

    for borough, cluster in zip(absolute_df.index, labels):

        membership_results.append({
            "Representation": "Absolute",
            "Algorithm": "K-Means",
            "Number of Clusters": k,
            "Borough": borough,
            "Cluster": cluster
        })

    silhouette = silhouette_score(X_absolute, labels)

    davies_bouldin = davies_bouldin_score(
        X_absolute, labels
    )

    calinski_harabasz = calinski_harabasz_score(
        X_absolute, labels
    )

    clustering_results.append({
        "Representation": "Absolute",
        "Algorithm": "K-Means",
        "Number of Clusters": k,
        "Silhouette Score": silhouette,
        "Davies-Bouldin Index": davies_bouldin,
        "Calinski-Harabasz Score": calinski_harabasz,
        "Cluster Sizes": ", ".join(
            str((labels == cluster_id).sum())
            for cluster_id in range(k)
        )
    })

    print(f"\nNumber of clusters: {k}")
    print("Cluster sizes:")

    for cluster_id in range(k):

        cluster_size = (labels == cluster_id).sum()

        print(
            f"  Cluster {cluster_id}: "
            f"{cluster_size} boroughs"
        )

    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Davies-Bouldin Index: {davies_bouldin:.4f}")
    print(
        f"Calinski-Harabasz Score: "
        f"{calinski_harabasz:.4f}"
    )

print("\nAGGLOMERATIVE CLUSTERING: ABSOLUTE CONSUMPTION")
print("-" * 60)


for k in range(2, 7):

    agglomerative = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )

    labels = agglomerative.fit_predict(X_absolute)

    for borough, cluster in zip(absolute_df.index, labels):

        membership_results.append({
            "Representation": "Absolute",
            "Algorithm": "Agglomerative",
            "Number of Clusters": k,
            "Borough": borough,
            "Cluster": cluster
        })

    silhouette = silhouette_score(X_absolute, labels)

    davies_bouldin = davies_bouldin_score(
        X_absolute, labels
    )

    calinski_harabasz = calinski_harabasz_score(
        X_absolute, labels
    )

    clustering_results.append({
        "Representation": "Absolute",
        "Algorithm": "Agglomerative",
        "Number of Clusters": k,
        "Silhouette Score": silhouette,
        "Davies-Bouldin Index": davies_bouldin,
        "Calinski-Harabasz Score": calinski_harabasz,
        "Cluster Sizes": ", ".join(
            str((labels == cluster_id).sum())
            for cluster_id in range(k)
        )
    })

    print(f"\nNumber of clusters: {k}")
    print("Cluster sizes:")

    for cluster_id in range(k):

        cluster_size = (labels == cluster_id).sum()

        print(
            f"  Cluster {cluster_id}: "
            f"{cluster_size} boroughs"
        )

    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Davies-Bouldin Index: {davies_bouldin:.4f}")
    print(
        f"Calinski-Harabasz Score: "
        f"{calinski_harabasz:.4f}"
    )

print("\nK-MEANS CLUSTERING: STANDARDISED CONSUMPTION")
print("-" * 60)


for k in range(2, 7):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_standardised)

    for borough, cluster in zip(standardised_df.index, labels):

        membership_results.append({
            "Representation": "Standardised",
            "Algorithm": "K-Means",
            "Number of Clusters": k,
            "Borough": borough,
            "Cluster": cluster
        })

    silhouette = silhouette_score(
        X_standardised, labels
    )

    davies_bouldin = davies_bouldin_score(
        X_standardised, labels
    )

    calinski_harabasz = calinski_harabasz_score(
        X_standardised, labels
    )

    clustering_results.append({
        "Representation": "Standardised",
        "Algorithm": "K-Means",
        "Number of Clusters": k,
        "Silhouette Score": silhouette,
        "Davies-Bouldin Index": davies_bouldin,
        "Calinski-Harabasz Score": calinski_harabasz,
        "Cluster Sizes": ", ".join(
            str((labels == cluster_id).sum())
            for cluster_id in range(k)
        )
    })

    print(f"\nNumber of clusters: {k}")
    print("Cluster sizes:")

    for cluster_id in range(k):

        cluster_size = (labels == cluster_id).sum()

        print(
            f"  Cluster {cluster_id}: "
            f"{cluster_size} boroughs"
        )

    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Davies-Bouldin Index: {davies_bouldin:.4f}")
    print(
        f"Calinski-Harabasz Score: "
        f"{calinski_harabasz:.4f}"
    )

print(
    "\nAGGLOMERATIVE CLUSTERING: "
    "STANDARDISED CONSUMPTION"
)
print("-" * 60)


for k in range(2, 7):

    agglomerative = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )

    labels = agglomerative.fit_predict(
        X_standardised
    )

    for borough, cluster in zip(standardised_df.index, labels):

        membership_results.append({
            "Representation": "Standardised",
            "Algorithm": "Agglomerative",
            "Number of Clusters": k,
            "Borough": borough,
            "Cluster": cluster
        })

    silhouette = silhouette_score(
        X_standardised, labels
    )

    davies_bouldin = davies_bouldin_score(
        X_standardised, labels
    )

    calinski_harabasz = calinski_harabasz_score(
        X_standardised, labels
    )

    clustering_results.append({
        "Representation": "Standardised",
        "Algorithm": "Agglomerative",
        "Number of Clusters": k,
        "Silhouette Score": silhouette,
        "Davies-Bouldin Index": davies_bouldin,
        "Calinski-Harabasz Score": calinski_harabasz,
        "Cluster Sizes": ", ".join(
            str((labels == cluster_id).sum())
            for cluster_id in range(k)
        )
    })

    print(f"\nNumber of clusters: {k}")
    print("Cluster sizes:")

    for cluster_id in range(k):

        cluster_size = (labels == cluster_id).sum()

        print(
            f"  Cluster {cluster_id}: "
            f"{cluster_size} boroughs"
        )

    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Davies-Bouldin Index: {davies_bouldin:.4f}")
    print(
        f"Calinski-Harabasz Score: "
        f"{calinski_harabasz:.4f}"
    )

print("\nBOROUGH MEMBERSHIP: TWO-CLUSTER SOLUTIONS")
print("-" * 60)


datasets = {
    "Absolute consumption": X_absolute,
    "Standardised consumption": X_standardised
}


for representation, X in datasets.items():

    print(f"\nRepresentation: {representation}")

    for method in ["K-Means", "Agglomerative"]:

        if method == "K-Means":

            model = KMeans(
                n_clusters=2,
                random_state=42,
                n_init=10
            )

        else:

            model = AgglomerativeClustering(
                n_clusters=2,
                linkage="ward"
            )

        labels = model.fit_predict(X)

        print(f"\nMethod: {method}")

        for cluster_id in sorted(set(labels)):

            members = absolute_df.index[
                labels == cluster_id
            ].tolist()

            print(
                f"  Cluster {cluster_id} "
                f"({len(members)} boroughs):"
            )

            for borough in members:

                print(f"    - {borough}")


results_df = pd.DataFrame(clustering_results)

print("\nSUMMARY OF CLUSTERING METRICS")
print("----------------------------------------")

print(results_df.to_string(index=False))


results_file = (
    project_folder
    / "Results"
    / "clustering_metrics.csv"
)

results_df.to_csv(results_file, index=False)

print(f"\nClustering metrics saved to: {results_file}")


membership_df = pd.DataFrame(membership_results)

print("\nSUMMARY OF BOROUGH CLUSTER MEMBERSHIPS")
print("----------------------------------------")

print(membership_df.head(10).to_string(index=False))

print(f"\nTotal membership records: {len(membership_df)}")

membership_file = (
    project_folder
    / "Results"
    / "borough_cluster_memberships.csv"
)

membership_df.to_csv(membership_file, index=False)

print(
    f"\nBorough cluster memberships saved to: "
    f"{membership_file}"
)
