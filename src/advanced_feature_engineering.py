
from pathlib import Path
import pandas as pd
import numpy as np


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "Indian-Railway-Network-and-Delays"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

DELAY_FILE = RAW_DIR / "train_routes_delays_Sep2024.csv"
CENTRALITY_FILE = REPORTS_DIR / "graph_centrality.csv"

OUTPUT_FILE = PROCESSED_DIR / "railway_advanced_dataset.csv"


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

print("\nLoading railway datasets...")

delay_df = pd.read_csv(DELAY_FILE)
centrality_df = pd.read_csv(CENTRALITY_FILE)

print("Delay dataset:", delay_df.shape)
print("Centrality dataset:", centrality_df.shape)


# --------------------------------------------------
# 2. CLEAN BASIC COLUMNS
# --------------------------------------------------

required_columns = [
    "train", "date", "station", "sch_arr", "arr_delay"
]

missing_columns = [
    col for col in required_columns
    if col not in delay_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required delay columns: {missing_columns}"
    )

delay_df["train"] = delay_df["train"].astype(str).str.strip()
delay_df["station"] = delay_df["station"].astype(str).str.strip()

delay_df["date"] = pd.to_datetime(
    delay_df["date"], errors="coerce"
).dt.normalize()

delay_df["arr_delay"] = pd.to_numeric(
    delay_df["arr_delay"], errors="coerce"
)

delay_df = delay_df.dropna(
    subset=["date", "station", "arr_delay"]
).copy()

delay_df = delay_df.sort_values(
    ["station", "date"]
).reset_index(drop=True)


# --------------------------------------------------
# 3. DATE AND TIME FEATURES
# --------------------------------------------------

delay_df["day"] = delay_df["date"].dt.day

delay_df["day_of_week"] = delay_df["date"].dt.dayofweek

delay_df["is_weekend"] = (
    delay_df["day_of_week"] >= 5
).astype(int)

scheduled_time = pd.to_datetime(
    delay_df["sch_arr"],
    format="%I:%M %p",
    errors="coerce"
)

delay_df["scheduled_arrival_hour"] = (
    scheduled_time.dt.hour
)

delay_df["scheduled_arrival_minute"] = (
    scheduled_time.dt.minute
)

print("\nDate and time features created.")


# --------------------------------------------------
# 4. GRAPH CENTRALITY FEATURES
# --------------------------------------------------

graph_features = [
    "degree",
    "degree_centrality",
    "weighted_degree",
    "betweenness",
    "closeness"
]

missing_graph_columns = [
    col for col in ["station"] + graph_features
    if col not in centrality_df.columns
]

if missing_graph_columns:
    raise ValueError(
        f"Missing graph columns: {missing_graph_columns}"
    )

centrality_df["station"] = (
    centrality_df["station"].astype(str).str.strip()
)

centrality_df = centrality_df[
    ["station"] + graph_features
].drop_duplicates(subset=["station"])

for col in graph_features:
    centrality_df[col] = pd.to_numeric(
        centrality_df[col], errors="coerce"
    )

delay_df = delay_df.merge(
    centrality_df,
    on="station",
    how="left",
    validate="many_to_one"
)

for col in graph_features:
    delay_df[col] = delay_df[col].fillna(0)

print("Graph centrality features merged.")



# --------------------------------------------------
# 5. BUILD HISTORICAL STATION FEATURES
# --------------------------------------------------

print("\nBuilding historical station features...")

daily_station = (
    delay_df.groupby(["station", "date"])
    .agg(
        daily_mean_delay=("arr_delay", "mean"),
        daily_median_delay=("arr_delay", "median"),
        daily_delay_count=("arr_delay", "size"),
        daily_on_time_rate=(
            "arr_delay",
            lambda x: (x <= 0).mean()
        )
    )
    .reset_index()
    .sort_values(["station", "date"])
    .reset_index(drop=True)
)

# Previous observed station-day
grouped = daily_station.groupby("station", sort=False)

daily_station["station_previous_mean_delay"] = (
    grouped["daily_mean_delay"].shift(1)
)

daily_station["station_previous_median_delay"] = (
    grouped["daily_median_delay"].shift(1)
)

daily_station["station_previous_record_count"] = (
    grouped["daily_delay_count"].shift(1)
)

daily_station["station_previous_on_time_rate"] = (
    grouped["daily_on_time_rate"].shift(1)
)

# Rolling historical features: previous observations only
for window in [3, 7]:

    daily_station[f"station_rolling_mean_{window}"] = (
        daily_station.groupby("station")[
            "daily_mean_delay"
        ].transform(
            lambda s: s.shift(1).rolling(
                window=window, min_periods=1
            ).mean()
        )
    )

daily_station["station_rolling_median_7"] = (
    daily_station.groupby("station")[
        "daily_median_delay"
    ].transform(
        lambda s: s.shift(1).rolling(
            window=7, min_periods=1
        ).median()
    )
)

daily_station["station_rolling_on_time_rate_7"] = (
    daily_station.groupby("station")[
        "daily_on_time_rate"
    ].transform(
        lambda s: s.shift(1).rolling(
            window=7, min_periods=1
        ).mean()
    )
)

daily_station["station_rolling_count_7"] = (
    daily_station.groupby("station")[
        "daily_delay_count"
    ].transform(
        lambda s: s.shift(1).rolling(
            window=7, min_periods=1
        ).sum()
    )
)

history_features = [
    "station_previous_mean_delay",
    "station_previous_median_delay",
    "station_previous_record_count",
    "station_previous_on_time_rate",
    "station_rolling_mean_3",
    "station_rolling_mean_7",
    "station_rolling_median_7",
    "station_rolling_on_time_rate_7",
    "station_rolling_count_7"
]

history_df = daily_station[
    ["station", "date"] + history_features
].copy()

delay_df = delay_df.merge(
    history_df,
    on=["station", "date"],
    how="left",
    validate="many_to_one"
)

delay_df["has_station_history"] = (
    delay_df["station_previous_mean_delay"].notna()
).astype(int)

delay_df[history_features] = (
    delay_df[history_features].fillna(0)
)

print("Historical station features created.")


# --------------------------------------------------
# 6. FINAL DATASET
# --------------------------------------------------

final_columns = [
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
    "closeness",

    "station_previous_mean_delay",
    "station_previous_median_delay",
    "station_previous_record_count",
    "station_previous_on_time_rate",
    "station_rolling_mean_3",
    "station_rolling_mean_7",
    "station_rolling_median_7",
    "station_rolling_on_time_rate_7",
    "station_rolling_count_7",
    "has_station_history",

    "arr_delay"
]

final_df = delay_df[final_columns].copy()

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

final_df.to_csv(OUTPUT_FILE, index=False)


# --------------------------------------------------
# 7. VALIDATION
# --------------------------------------------------

print("\n" + "=" * 55)
print("ADVANCED FEATURE ENGINEERING COMPLETE")
print("=" * 55)

print("\nFinal dataset shape:", final_df.shape)

print("\nFeatures:")
for col in final_df.columns:
    print("-", col)

print("\nMissing values:")
print(final_df.isnull().sum())

print("\nHistorical feature summary:")
print(
    final_df[
        history_features + ["has_station_history"]
    ].describe().round(2)
)

print("\nStation history availability:")
print(
    final_df["has_station_history"].value_counts(
        normalize=True
    ).mul(100).round(2).astype(str) + "%"
)

print("\nDate range:")
print(final_df["day"].min(), "to", final_df["day"].max())

print("\nSaved to:")
print(OUTPUT_FILE)

print("\nNext step: advanced model training.")
