
import pandas as pd
import json

BASE = "data/raw/Indian-Railway-Network-and-Delays/"

df = pd.read_csv(BASE + "train_routes_delays_Sep2024.csv")

# Load station-to-zone mapping
with open(BASE + "stations_zones_mapping.json", "r") as f:
    zone_mapping = json.load(f)

# Station-level analysis
station_stats = (
    df.groupby("station")
    .agg(
        observations=("arr_delay", "size"),
        mean_delay=("arr_delay", "mean"),
        median_delay=("arr_delay", "median"),
        p90_delay=("arr_delay", lambda x: x.quantile(0.90))
    )
    .reset_index()
)

station_stats["zone"] = station_stats["station"].map(zone_mapping)

# Exclude stations with very few observations from rankings
eligible = station_stats[
    station_stats["observations"] >= 100
].copy()

print("\n--- TOP 20 STATIONS BY MEAN DELAY ---")
print(
    eligible.sort_values("mean_delay", ascending=False)
    .head(20).round(2).to_string(index=False)
)

print("\n--- TOP 20 STATIONS BY MEDIAN DELAY ---")
print(
    eligible.sort_values("median_delay", ascending=False)
    .head(20).round(2).to_string(index=False)
)

# Zone-level analysis
zone_stats = (
    df.assign(zone=df["station"].map(zone_mapping))
    .groupby("zone")
    .agg(
        observations=("arr_delay", "size"),
        mean_delay=("arr_delay", "mean"),
        median_delay=("arr_delay", "median")
    )
    .reset_index()
)

print("\n--- ZONE-WISE DELAY ANALYSIS ---")
print(
    zone_stats.sort_values("mean_delay", ascending=False)
    .round(2).to_string(index=False)
)

# Save results
station_stats.to_csv(
    "reports/station_delay_analysis.csv", index=False
)

zone_stats.to_csv(
    "reports/zone_delay_analysis.csv", index=False
)

print("\nAnalysis saved successfully.")
