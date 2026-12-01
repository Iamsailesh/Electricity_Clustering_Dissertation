
from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

project_folder = (
    Path.home()
    / "Desktop"
    / "Electricity_Clustering_Dissertation"
)

time_windows = {
    "Window 1": (2007, 2015),
    "Window 2": (2010, 2018),
    "Window 3": (2013, 2021),
    "Window 4": (2016, 2024)
}

for window, years in time_windows.items():
    print(f"{window}: {years[0]}–{years[1]}")


data_file = (
    project_folder
    / "Data"
    / "Processed"
    / "london_electricity_2007_2024.csv"
)

london_data = pd.read_csv(data_file)

for window, (start_year, end_year) in time_windows.items():

    window_data = london_data[
        (london_data["Year"] >= start_year)
        & (london_data["Year"] <= end_year)
    ]

    borough_year = window_data.pivot(
        index="LA",
        columns="Year",
        values="Domestic_mean_consumption_kWh_per_household"
    )

    print(f"\n{window}: {start_year}–{end_year}")
    print("Data shape:", borough_year.shape)
    print("Missing values:", borough_year.isna().sum().sum())

stability_results = []
window_memberships = []

for window, (start_year, end_year) in time_windows.items():

    window_data = london_data[
        (london_data["Year"] >= start_year)
        & (london_data["Year"] <= end_year)
    ]

    borough_year = window_data.pivot(
        index="LA",
        columns="Year",
        values="Domestic_mean_consumption_kWh_per_household"
    )

    X_absolute = borough_year.values
    borough_standardised = borough_year.sub(
        borough_year.mean(axis=1), axis=0
    ).div(
        borough_year.std(axis=1), axis=0
    )

    X_standardised = borough_standardised.values

    representations = {
        "Absolute": X_absolute,
        "Standardised": X_standardised
    }

    for representation, X in representations.items():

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

                for borough, cluster in zip(borough_year.index, labels):
                    window_memberships.append({
                        "Window": window,
                        "Start Year": start_year,
                        "End Year": end_year,
                        "Representation": representation,
                        "Algorithm": algorithm,
                        "Number of Clusters": k,
                        "Borough": borough,
                        "Cluster": cluster
                    })

    print(f"Clustering completed for {window} ({start_year}–{end_year})")

window_pairs = [
    ("Window 1", "Window 2"),
    ("Window 2", "Window 3"),
    ("Window 3", "Window 4")
]

for representation in ["Absolute", "Standardised"]:

    for algorithm in ["K-Means", "Agglomerative"]:

        for k in range(2, 7):

            for window_a, window_b in window_pairs:

                membership_a = [
                    item for item in window_memberships
                    if item["Window"] == window_a
                    and item["Representation"] == representation
                    and item["Algorithm"] == algorithm
                    and item["Number of Clusters"] == k
                ]

                membership_b = [
                    item for item in window_memberships
                    if item["Window"] == window_b
                    and item["Representation"] == representation
                    and item["Algorithm"] == algorithm
                    and item["Number of Clusters"] == k
                ]
                membership_a = sorted(
                    membership_a, key=lambda x: x["Borough"]
                )
                membership_b = sorted(
                    membership_b, key=lambda x: x["Borough"]
                )
                labels_a = [item["Cluster"] for item in membership_a]
                labels_b = [item["Cluster"] for item in membership_b]
                ari = adjusted_rand_score(labels_a, labels_b)

                stability_results.append({
                    "Representation": representation,
                    "Algorithm": algorithm,
                    "Number of Clusters": k,
                    "Window A": window_a,
                    "Window B": window_b,
                    "ARI": ari
                })

print("\nTemporal stability analysis completed.")
print("Total ARI comparisons:", len(stability_results))

stability_df = pd.DataFrame(stability_results)

print("\nFirst 10 ARI results:")
print(stability_df.head(10).to_string(index=False))

stability_file = (
    project_folder
    / "Results"
    / "temporal_stability_ARI.csv"
)

stability_df.to_csv(stability_file, index=False)

print(f"\nARI results saved to: {stability_file}")

stability_summary = stability_df.groupby(
    ["Representation", "Algorithm", "Number of Clusters"]
)["ARI"].agg(
    ["mean", "min", "max"]
).reset_index()

print("\nTemporal Stability Summary:")
print(stability_summary.to_string(index=False))

summary_file = (
    project_folder
    / "Results"
    / "temporal_stability_summary.csv"
)

stability_summary.to_csv(summary_file, index=False)

print(f"\nSummary saved to: {summary_file}")
