import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load datasets
delay_df = pd.read_csv(
    DATA_DIR / "raw/Indian-Railway-Network-and-Delays/train_routes_delays_Sep2024.csv"
)

centrality_df = pd.read_csv(
    BASE_DIR / "reports/graph_centrality.csv"
)

# Display information
print("Delay dataset:", delay_df.shape)
print("Centrality dataset:", centrality_df.shape)

print("\nDelay columns:")
print(delay_df.columns.tolist())

print("\nCentrality columns:")
print(centrality_df.columns.tolist())

print("\nFirst 5 delay records:")
print(delay_df.head())

print("\nChecking station columns:")

print(delay_df[["station"]].head())
print(centrality_df[["station"]].head())

print("Unique delay stations:", delay_df["station"].nunique())
print("Unique graph stations:", centrality_df["station"].nunique())

print("Common stations:",
      len(set(delay_df["station"]) & set(centrality_df["station"])))

merged_df = delay_df.merge(
    centrality_df,
    on="station",
    how="left"
)

print("\nMerged dataset:", merged_df.shape)

print("\nMissing graph values:")
print(merged_df["degree"].isna().sum())

print("\nMerged sample:")
print(merged_df.head())

graph_columns = [
    "degree",
    "degree_centrality",
    "weighted_degree",
    "betweenness",
    "closeness"
]

merged_df[graph_columns] = merged_df[graph_columns].fillna(0)

print("\nMissing values after treatment:")
print(merged_df[graph_columns].isna().sum())

print("\nFinal dataset shape:", merged_df.shape)

# Convert date column
merged_df["date"] = pd.to_datetime(merged_df["date"])

# Create date features
merged_df["day"] = merged_df["date"].dt.day
merged_df["day_of_week"] = merged_df["date"].dt.dayofweek
merged_df["is_weekend"] = (
    merged_df["day_of_week"] >= 5
).astype(int)

print("\nDate features created:")
print(merged_df[["date", "day", "day_of_week", "is_weekend"]].head())

print("\nDataset shape:", merged_df.shape)

# Extract scheduled arrival hour
merged_df["scheduled_arrival_hour"] = pd.to_datetime(
    merged_df["sch_arr"],
    format="%I:%M %p"
).dt.hour

# Extract scheduled arrival minute
merged_df["scheduled_arrival_minute"] = pd.to_datetime(
    merged_df["sch_arr"],
    format="%I:%M %p"
).dt.minute

print("\nScheduled time features:")
print(merged_df[
    ["sch_arr", "scheduled_arrival_hour", "scheduled_arrival_minute"]
].head())

print("\nFinal shape:", merged_df.shape)

# Select prediction features
features = [
    "train",
    "station",
    "day",
    "day_of_week",
    "is_weekend",
    "scheduled_arrival_hour",
    "scheduled_arrival_minute",
    "degree",
    "degree_centrality",
    "weighted_degree",
    "betweenness",
    "closeness"
]

target = "arr_delay"

ml_df = merged_df[features + [target]].copy()

# Save processed dataset
output_path = DATA_DIR / "processed/railway_ml_dataset.csv"
ml_df.to_csv(output_path, index=False)

print("\nFinal ML dataset:", ml_df.shape)
print("\nSaved to:", output_path)
print("\nMissing values:")
print(ml_df.isnull().sum())
print("\nSample:")
print(ml_df.head())