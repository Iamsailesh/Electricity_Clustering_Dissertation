
from pathlib import Path
import pandas as pd

project_folder = Path(__file__).resolve().parent.parent

data_file = (
    project_folder
    / "Data"
    / "Processed"
    / "london_electricity_2007_2024.csv"
)

df = pd.read_csv(data_file)

print("DATA PREPARATION")
print("-" * 40)
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

consumption_column = "Domestic_mean_consumption_kWh_per_household"

analysis_data = df[
    ["Year", "LA", consumption_column]
].copy()

print("\nSELECTED ANALYSIS DATA")
print("-" * 40)
print("Shape:", analysis_data.shape)
print(analysis_data.head())
print("\nMissing values:")
print(analysis_data.isna().sum().to_string())

borough_year = analysis_data.pivot(
    index="LA",
    columns="Year",
    values=consumption_column
)

print("\nBOROUGH-BY-YEAR TABLE")
print("-" * 40)
print("Shape:", borough_year.shape)
print(borough_year.head())
print("\nMissing values:", borough_year.isna().sum().sum())

borough_standardised = borough_year.sub(
    borough_year.mean(axis=1), axis=0
).div(
    borough_year.std(axis=1), axis=0
)


print("\nStandardised values for City of London:")
print(borough_standardised.loc["City of London"].round(2))

print("\nMean of standardised values:")
print(borough_standardised.loc["City of London"].mean().round(4))

print("\nStandard deviation of standardised values:")
print(borough_standardised.loc["City of London"].std().round(4))






print("\nSTANDARDISED CONSUMPTION DATA")
print("-" * 40)
print("Shape:", borough_standardised.shape)
print(borough_standardised.head())
print("\nMissing values:", borough_standardised.isna().sum().sum())

output_folder = project_folder / "Data" / "Processed"
output_folder.mkdir(parents=True, exist_ok=True)

borough_year.to_csv(
    output_folder / "borough_year_absolute.csv"
)

borough_standardised.to_csv(
    output_folder / "borough_year_standardised.csv"
)

print("\nCLUSTERING DATA SAVED")
print("Absolute data:", output_folder / "borough_year_absolute.csv")
print("Standardised data:", output_folder / "borough_year_standardised.csv")
