
from pathlib import Path
import pandas as pd

project_folder = Path(__file__).resolve().parent.parent
data_file = (
    project_folder
    / "Data"
    / "Raw"
    / "elec_LA_stacked_2005-2024.csv"
)

if not data_file.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {data_file}"
    )

df = pd.read_csv(data_file, encoding="cp1252")

print("DATASET INSPECTION")
print("-" * 40)
print(f"Dataset location: {data_file}")
print(f"Number of rows: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())

print("\nYear range:")
print(df["Year"].min(), "to", df["Year"].max())

print("\nMissing values in each column:")
print(df.isna().sum().to_string())


consumption_column = (
    "Domestic_mean_consumption_kWh_per_household"
)

df["LA"] = (
    df["LA"]
    .astype("string")
    .str.replace("\u00a0", " ", regex=False)
    .str.strip()
)

print("\nYEAR DATA TYPE:", df["Year"].dtype)
print("ALL YEARS IN DATA:", sorted(df["Year"].unique()))
print("REGION VALUES:", sorted(df["Region"].dropna().unique()))

london_regions = ["London", "Inner London", "Outer London"]

london_data = df[
    (df["Region"].isin(london_regions)) &
    (df["Year"] >= 2007) &
    (df["Year"] <= 2024)
].copy()

print("\nLONDON RECORD COUNTS BY YEAR")
print(
    df[df["Region"] == "London"]
    .groupby("Year")
    .size()
    .to_string()
)

print("\nREGIONAL LABELS FROM 2015 ONWARDS")
print(
    df.loc[df["Year"] >= 2015]
    .groupby(["Year", "Region"])
    .size()
    .to_string()
)

print("\nLONDON ANALYSIS DATA")
print("-" * 40)

print("Number of rows:", len(london_data))
print("Number of local authorities:", london_data["LA"].nunique())
print("Years covered:", sorted(london_data["Year"].unique()))

print(
    "Missing household consumption values:",
    london_data[consumption_column].isna().sum()
)

print("\nRecords per year:")
print(london_data.groupby("Year").size().to_string())
print("\nLocal authorities:")
print(sorted(london_data["LA"].unique()))

output_folder = project_folder / "Data" / "Processed"
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "london_electricity_2007_2024.csv"

london_data.to_csv(output_file, index=False)

print("\nPREPARED DATA SAVED")
print(output_file)