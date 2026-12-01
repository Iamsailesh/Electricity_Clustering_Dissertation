
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


project_folder = Path(__file__).resolve().parent.parent

data_file = (
    project_folder
    / "Data"
    / "Processed"
    / "borough_year_absolute.csv"
)

df = pd.read_csv(data_file, index_col=0)

print("EXPLORATORY DATA ANALYSIS")
print("-" * 40)
print("Dataset shape:", df.shape)
print("Years:", df.columns.tolist())

print("\nFIRST FIVE LOCAL AUTHORITIES")
print(df.head())
print("\nYEARLY CONSUMPTION SUMMARY")
print("-" * 40)

yearly_summary = pd.DataFrame({
    "Mean": df.mean(axis=0),
    "Minimum": df.min(axis=0),
    "Maximum": df.max(axis=0),
    "Standard deviation": df.std(axis=0)
})

print(yearly_summary.round(2).to_string())

borough_averages = df.mean(axis=1).sort_values(ascending=False)

print("\nBOROUGH AVERAGE CONSUMPTION, 2007–2024")
print("-" * 40)

print("\nTop five highest-consuming local authorities:")
print(borough_averages.head(5).round(2).to_string())

print("\nTop five lowest-consuming local authorities:")
print(borough_averages.tail(5).sort_values().round(2).to_string())

yearly_mean = df.mean(axis=0)

plt.figure(figsize=(10, 5))
plt.plot(
    yearly_mean.index.astype(int),
    yearly_mean.values,
    marker="o"
)

plt.title("Average Domestic Electricity Consumption Across London, 2007–2024")
plt.xlabel("Year")
plt.ylabel("Mean consumption (kWh per household)")
plt.xticks(yearly_mean.index.astype(int), rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
output_folder = project_folder / "Results"
output_folder.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_folder / "yearly_mean_consumption.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


borough_averages = df.mean(axis=1).sort_values()

plt.figure(figsize=(10, 9))

plt.barh(
    borough_averages.index,
    borough_averages.values
)

plt.title(
    "Average Domestic Electricity Consumption by London Local Authority, 2007–2024"
)
plt.xlabel("Mean consumption (kWh per household)")
plt.ylabel("Local authority")

plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_folder / "borough_average_consumption.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


plt.figure(figsize=(12, 7))

for borough in df.index:
    plt.plot(
        df.columns.astype(int),
        df.loc[borough].values,
        alpha=0.6,
        linewidth=1
    )

plt.title(
    "Domestic Electricity Consumption Trends by London Local Authority, 2007–2024"
)
plt.xlabel("Year")
plt.ylabel("Mean consumption (kWh per household)")
plt.xticks(df.columns.astype(int), rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_folder / "borough_consumption_trends.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


plt.figure(figsize=(15, 10))

plt.imshow(
    df.values,
    aspect="auto",
    cmap="YlOrRd",
    interpolation="nearest"
)

plt.title(
    "Domestic Electricity Consumption Heatmap by London Local Authority, 2007–2024"
)
plt.xlabel("Year")
plt.ylabel("Local authority")

plt.xticks(
    range(len(df.columns)),
    df.columns,
    rotation=45
)

plt.yticks(
    range(len(df.index)),
    df.index
)

plt.colorbar(
    label="Mean consumption (kWh per household)"
)

plt.tight_layout()

plt.savefig(
    output_folder / "borough_consumption_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


standardised_file = (
    project_folder
    / "Data"
    / "Processed"
    / "borough_year_standardised.csv"
)

standardised_df = pd.read_csv(
    standardised_file,
    index_col=0
)

plt.figure(figsize=(15, 10))

plt.imshow(
    standardised_df.values,
    aspect="auto",
    cmap="RdBu_r",
    interpolation="nearest",
    vmin=-2,
    vmax=2
)

plt.title(
    "Standardised Domestic Electricity Consumption by London Local Authority, 2007–2024"
)
plt.xlabel("Year")
plt.ylabel("Local authority")

plt.xticks(
    range(len(standardised_df.columns)),
    standardised_df.columns,
    rotation=45
)

plt.yticks(
    range(len(standardised_df.index)),
    standardised_df.index
)

plt.colorbar(
    label="Standardised consumption (z-score)"
)

plt.tight_layout()

plt.savefig(
    output_folder / "borough_standardised_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


top_five_boroughs = borough_averages.sort_values(
    ascending=False
).head(5).index

plt.figure(figsize=(11, 6))

for borough in top_five_boroughs:
    plt.plot(
        df.columns.astype(int),
        df.loc[borough].values,
        marker="o",
        linewidth=2,
        label=borough
    )

plt.title(
    "Consumption Trends for Five Highest-Average London Local Authorities, 2007–2024"
)
plt.xlabel("Year")
plt.ylabel("Mean consumption (kWh per household)")
plt.xticks(df.columns.astype(int), rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_folder / "top_five_borough_trends.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

