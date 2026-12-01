# London Domestic Electricity Consumption Clustering (2007–2024)

## Project Overview

This project was developed as part of the MSc IT with Data Analytics dissertation at the University of the West of Scotland.

The research investigates how data representation, clustering algorithms and observation periods affect the identification, interpretability and temporal stability of domestic electricity consumption groups across London's 33 local authorities.

## Dataset

- Source: Department for Energy Security and Net Zero (DESNZ)
- Study period: 2007–2024
- Local authorities: 33
- Total observations: 594
- Variable: Annual mean domestic electricity consumption per household (kWh)

Original data source:
https://www.gov.uk/government/statistical-data-sets/stacked-electricity-consumption-statistics-data

## Methodology

- Data cleaning and preparation
- Exploratory data analysis
- Absolute consumption analysis
- Z-score standardisation
- K-Means clustering
- Agglomerative Clustering (Ward linkage)
- Temporal stability analysis
- Sensitivity analysis excluding the City of London

## Evaluation Metrics

- Silhouette Score
- Davies–Bouldin Index
- Calinski–Harabasz Score
- Adjusted Rand Index (ARI)

## Repository Contents

- 17 Python scripts
- Raw and processed datasets
- Clustering results
- Temporal stability results
- Sensitivity analysis results
- Generated figures and visualisations

## Installation

Install the required Python libraries:

    python3 -m pip install -r requirements.txt

## Execution Order

1. Data cleaning and preparation
2. Exploratory data analysis
3. Clustering and evaluation
4. Temporal stability analysis
5. Sensitivity analysis

## Key Findings

Absolute consumption generally produced higher internal validation scores and greater temporal stability.

Standardised consumption revealed similarities in relative consumption patterns.

The City of London significantly influenced the clustering results.

No single clustering configuration performed best across all evaluation criteria.

## Purpose

This repository supports the transparency and reproducibility of the dissertation research.